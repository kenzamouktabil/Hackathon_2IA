"""Leaf wetness duration (dh) with a physics-informed recurrent network (PINN) alone — no gradient boosting.

Pipeline
--------
1. Hourly frame (pinn_frame.py): range filtering, complete hourly grid, physical drivers (net radiation,
   clearness index, Penman-Monteith of a wet surface, dew point depressions, solar geometry), regime flag.
2. PINN (pinn_physics.py): a bidirectional GRU predicts the unmeasured physical states of the leaf (leaf-air
   temperature offset, cloud fraction, boundary layer, water film), which feed the leaf energy balance, the water
   film and the hygroscopic sorption recursions. Output: wet probability of each hour; dh = sum over the day.
3. [fault_filter] / [fault_em] Treatment of the faults of the wetness sensor in the TRAINING target:
   - stage 1: PINNs trained out-of-fold (groups of stations) give "what the weather implies" for every station;
   - obvious faults (dead sensor at 0 h for >= 7 days while wetness is expected, stuck at 24 h) are removed;
   - [fault_em] every other day is weighted by its posterior probability of being reliable, estimated by EM on
     the mixture  N(mu, sigma^2) + U(-24, 24)  of the daily out-of-fold residuals (weights in the BCE);
     without fault_em: hand-set thresholds on a 21-day measured/predicted ratio (previous version).
4. [regime_flag] Sensor regime indicator (change of the wetness sensors in spring 2018), = 1 for the test years.
Final model: average of n_seeds PINNs trained on all training stations with the EM weights.
"""
import gc
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pinn_physics  # noqa: E402
from pinn_frame import pinn_frame, read_daily  # noqa: E402


def _log(*a):
    print("[pinn-model]", *a, flush=True)


def fault_flags(df, pred, win=21, lo=0.35, hi=2.5, zrun=7):
    """Sensor-fault flags: 21-day measured/predicted ratio outside [lo, hi] (use lo=-1, hi=inf to disable),
    runs of >= zrun days at 0 h while >= 1.5 h/day is expected, runs of >= 5 days stuck at 24 h."""
    d = pd.DataFrame({"s": df.station_id.values, "date": df.date_j.values, "y": df.dh.values, "p": pred},
                     index=df.index).sort_values(["s", "date"])
    g = d.groupby("s")
    so = g.y.transform(lambda x: x.rolling(win, center=True, min_periods=win // 2).sum())
    sp = g.p.transform(lambda x: x.rolling(win, center=True, min_periods=win // 2).sum())
    r = (so + win * 0.25) / (sp + win * 0.25)
    bad = (r < lo) | (r > hi)
    z = d.y <= 0.05
    rid = (z != z.groupby(d.s).shift()).cumsum()
    rl, rp = z.groupby(rid).transform("size"), d.p.groupby(rid).transform("sum")
    bad |= z & (rl >= zrun) & (rp >= rl * 1.5)
    f = d.y >= 23.9
    rid = (f != f.groupby(d.s).shift()).cumsum()
    fl, fp = f.groupby(rid).transform("size"), d.p.groupby(rid).transform("mean")
    bad |= f & (fl >= 5) & (fp < 14)
    return bad.reindex(df.index).fillna(False).values.astype(bool)


def em_reliability(resid, iters=200):
    """EM for  r ~ pi * N(mu, sigma^2) + (1 - pi) * U(-24, 24).  Returns tau_i = P(day i reliable | r_i)."""
    r = np.asarray(resid, dtype=float)
    pi, mu, sd = 0.9, 0.0, 2.0
    for _ in range(iters):
        g = pi * np.exp(-0.5 * ((r - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        tau = g / (g + (1 - pi) / 48.0)                       # E-step
        pi = tau.mean()                                        # M-step
        mu = (tau * r).sum() / tau.sum()
        sd = max(np.sqrt((tau * (r - mu) ** 2).sum() / tau.sum()), 0.1)
    return tau, (pi, mu, sd)


def daily_sum(h, p):
    s = pd.DataFrame({"station_id": h.station_id.values, "date_j": h.date_j.values, "p": p})
    return s.groupby(["station_id", "date_j"]).p.sum().rename("pred").reset_index()


class Model:
    def __init__(self, fault_filter=True, fault_em=True, regime_flag=True,
                 epochs=12, oof_epochs=8, n_seeds=2, n_folds=5, lr=3e-3, seed=0):
        self.fault_filter = fault_filter
        self.fault_em = fault_em
        self.regime_flag = regime_flag
        self.epochs, self.oof_epochs, self.n_seeds = epochs, oof_epochs, n_seeds
        self.n_folds, self.lr, self.seed = n_folds, lr, seed

    def _frame(self, folder, is_test):
        h = pinn_frame(folder, post_value=(1.0 if is_test else None) if self.regime_flag else 0.0)
        return h

    # ------------------------------------------------------------------ fit
    def fit(self, train_dir, external_dir=None):
        t0 = time.time()
        h = self._frame(train_dir, is_test=False)
        Xn, raw, y, valid, self.stats_ = pinn_physics.prepare(h)
        sid = h.station_id.values
        _log(f"hourly frame: {len(h)} hours, {h.station_id.nunique()} stations ({time.time() - t0:.0f} s); "
             f"device {pinn_physics.DEVICE}")
        d = read_daily(train_dir)[["station_id", "date_j", "dh"]]
        d = d[d.dh.notna()].reset_index(drop=True)
        wday = np.ones(len(d))

        # ---- 1. out-of-fold PINNs -> residuals -> sensor-fault treatment
        if self.fault_filter:
            stations = np.array(sorted(h.station_id.unique()))
            nf = int(max(2, min(self.n_folds, len(stations))))
            perm = np.random.RandomState(self.seed).permutation(stations)
            fold_of = {s: i % nf for i, s in enumerate(perm)}
            fold = h.station_id.map(fold_of).values
            p_oof = np.zeros(len(h), dtype=np.float32)
            for k in range(nf):
                t1 = time.time()
                tr, va = fold != k, np.where(fold == k)[0]
                m = pinn_physics.train(Xn[tr], raw[tr], y[tr], valid[tr], sid[tr], epochs=self.oof_epochs,
                                       lr=self.lr, seed=self.seed + k)
                p_oof[va] = pinn_physics.states(m, Xn[va], raw[va], sid[va])[:, 0]
                del m
                gc.collect()
                _log(f"out-of-fold PINN {k + 1}/{nf}: {time.time() - t1:.0f} s")
            dd = d.merge(daily_sum(h, p_oof), on=["station_id", "date_j"], how="left")
            pred = dd.pred.fillna(dd.dh.median()).values
            oof_mae = np.abs(dd.dh - pred).mean()
            if self.fault_em:
                bad = fault_flags(dd, pred, lo=-1.0, hi=np.inf)
                tau, (pi, mu, sd) = em_reliability(dd.dh.values - pred)
                wday = tau * (~bad)
                _log(f"out-of-fold MAE {oof_mae:.3f} h | run rules remove {bad.mean():.1%} days | EM pi={pi:.3f} "
                     f"mu={mu:.2f} sigma={sd:.2f} | {np.mean(tau < 0.5):.1%} days with weight < 0.5")
            else:
                bad = fault_flags(dd, pred)
                wday = (~bad).astype(float)
                _log(f"out-of-fold MAE {oof_mae:.3f} h | threshold filter removes {bad.mean():.1%} days")
        self.oof_done_ = self.fault_filter

        # hourly weight = weight of its day (0 = excluded); unlabelled hours are masked anyway
        wset = pd.Series(wday, index=pd.MultiIndex.from_frame(d[["station_id", "date_j"]]))
        hw = wset.reindex(pd.MultiIndex.from_frame(h[["station_id", "date_j"]])).fillna(0.0).values.astype("float32")

        # ---- 2. final PINNs on all training stations
        self.models_ = []
        for k in range(self.n_seeds):
            t1 = time.time()
            m = pinn_physics.train(Xn, raw, y, valid, sid, epochs=self.epochs, lr=self.lr,
                                   seed=self.seed + 100 + k, w=hw, verbose=True)
            self.models_.append(m)
            _log(f"final PINN {k + 1}/{self.n_seeds}: {time.time() - t1:.0f} s")
        _log(f"fit done in {time.time() - t0:.0f} s")
        return self

    # ------------------------------------------------------------------ predict
    def predict(self, test_dir, external_dir=None):
        h = self._frame(test_dir, is_test=True)
        Xn, raw, _, _, _ = pinn_physics.prepare(h, self.stats_)
        sid = h.station_id.values
        p = np.mean([pinn_physics.states(m, Xn, raw, sid)[:, 0] for m in self.models_], axis=0)
        s = daily_sum(h, p)
        d = read_daily(test_dir)[["station_id", "date_j"]]
        out = d.merge(s, on=["station_id", "date_j"], how="left")
        out["dh"] = np.clip(out.pred.fillna(out.pred.median()), 0, 24)
        return out.rename(columns={"date_j": "date"})[["station_id", "date", "dh"]]
