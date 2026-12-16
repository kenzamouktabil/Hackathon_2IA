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
5. [daily_l1] The PINN loss also contains an L1 term on the daily sum of the hourly wet probabilities
   (the evaluation metric is the daily MAE); training windows are aligned on whole days.
7. [unet_pinn_states] The 11 hourly physical states of out-of-fold PINNs (wet probability, leaf-air temperature
   offset, leaf dew-point depression, leaf RH, cloud fraction, water film, sorbed water, actual / potential latent
   heat flux, net radiation, sensible heat flux) are added as input channels of the U-Net (37 + 11 channels).
   Each training station gets the states of a PINN that never saw it (no leakage); at test time the U-Net predicts
   with the states of each of the fold PINNs and the predictions are averaged.
6. [unet_ensemble] A 1D U-Net (72-h window -> 24 hourly wet probabilities, trained with the same EM weights) is
   averaged with the PINN: two neural networks of different nature (recurrent + physics vs convolutional).
Final model: average of n_seeds PINNs (+ U-Nets) trained on all training stations with the EM weights.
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
    def __init__(self, fault_filter=True, fault_em=True, regime_flag=True, daily_l1=True, unet_ensemble=True,
                 unet_pinn_states=True, epochs=24, oof_epochs=24, n_seeds=2, n_folds=5, lr=3e-3, lam_d=0.05,
                 unet_epochs=15, unet_seeds=3, unet_base=48, unet_bs=512, unet_weight=0.5, seed=0):
        self.daily_l1, self.unet_ensemble, self.lam_d = daily_l1, unet_ensemble, lam_d
        self.unet_pinn_states = unet_pinn_states and unet_ensemble
        self.unet_epochs, self.unet_seeds, self.unet_base = unet_epochs, unet_seeds, unet_base
        self.unet_bs, self.unet_weight = unet_bs, unet_weight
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
        hour = h.heure.values.astype(int) if self.daily_l1 else None
        lam_d = self.lam_d if self.daily_l1 else 0.0
        _log(f"hourly frame: {len(h)} hours, {h.station_id.nunique()} stations ({time.time() - t0:.0f} s); "
             f"device {pinn_physics.DEVICE}")
        d = read_daily(train_dir)[["station_id", "date_j", "dh"]]
        d = d[d.dh.notna()].reset_index(drop=True)
        wday = np.ones(len(d))

        # ---- 1. out-of-fold PINNs -> (a) residuals -> sensor-fault treatment, (b) leak-free states for the U-Net
        self.fold_models_ = []
        S_oof = None
        if self.fault_filter or self.unet_pinn_states:
            stations = np.array(sorted(h.station_id.unique()))
            nf = int(max(2, min(self.n_folds, len(stations))))
            perm = np.random.RandomState(self.seed).permutation(stations)
            fold_of = {s: i % nf for i, s in enumerate(perm)}
            fold = h.station_id.map(fold_of).values
            S_oof = np.zeros((len(h), len(pinn_physics.STATE_NAMES)), dtype=np.float32)
            for k in range(nf):
                t1 = time.time()
                tr, va = fold != k, np.where(fold == k)[0]
                m = pinn_physics.train(Xn[tr], raw[tr], y[tr], valid[tr], sid[tr], epochs=self.oof_epochs,
                                       lr=self.lr, seed=self.seed + k,
                                       hour=None if hour is None else hour[tr], lam_d=lam_d)
                S_oof[va] = pinn_physics.states(m, Xn[va], raw[va], sid[va])
                if self.unet_pinn_states:
                    self.fold_models_.append(m)
                else:
                    del m
                gc.collect()
                _log(f"out-of-fold PINN {k + 1}/{nf}: {time.time() - t1:.0f} s")
            p_oof = S_oof[:, 0]
            dd = d.merge(daily_sum(h, p_oof), on=["station_id", "date_j"], how="left")
            pred = dd.pred.fillna(dd.dh.median()).values
            oof_mae = np.abs(dd.dh - pred).mean()
            if not self.fault_filter:
                _log(f"out-of-fold MAE {oof_mae:.3f} h (no fault filter)")
            elif self.fault_em:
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
                                   seed=self.seed + 100 + k, w=hw, verbose=True, hour=hour, lam_d=lam_d)
            self.models_.append(m)
            _log(f"final PINN {k + 1}/{self.n_seeds}: {time.time() - t1:.0f} s")
        states_df = None
        if self.unet_pinn_states:
            states_df = pd.DataFrame(S_oof, columns=pinn_physics.STATE_NAMES)
            states_df["station_id"], states_df["ts"] = h.station_id.values, h.ts.values
        del Xn, raw, y, valid, h, S_oof
        gc.collect()

        # ---- 3. 1D U-Net, second member of the ensemble (same EM weights)
        if self.unet_ensemble:
            from unet import train_unet
            hg, st = self._unet_grid(train_dir)
            A, di, uh, nc = self._unet_arrays(hg, st, is_test=False, states_df=states_df)
            del hg, states_df
            gc.collect()
            dw = d.assign(date=pd.to_datetime(d.date_j), w=wday)
            wset = pd.Series(dw.w.values, index=pd.MultiIndex.from_frame(dw[["station_id", "date"]]))
            uw = wset.reindex(pd.MultiIndex.from_frame(di[["station_id", "date"]])).fillna(0.0).values
            mk = uw > 0
            self.unets_ = []
            for k in range(self.unet_seeds):
                t1 = time.time()
                self.unets_.append(train_unet(A, di, uh, mk, weights=uw[mk], epochs=self.unet_epochs,
                                              bs=self.unet_bs, base=self.unet_base, seed=self.seed + 7 + k, nc=nc))
                _log(f"U-Net {k + 1}/{self.unet_seeds}: {time.time() - t1:.0f} s")
            del A, di, uh
            gc.collect()
        _log(f"fit done in {time.time() - t0:.0f} s")
        return self

    def _unet_grid(self, folder):
        from feats import hourly_grid, read_hourly, read_stations
        from unet import CH
        st = read_stations(folder)
        hg = hourly_grid(read_hourly(folder))
        hg = hg[["station_id", "ts", "date", "heure", "h"] + CH].copy()
        gc.collect()
        return hg, st

    def _unet_arrays(self, hg, st, is_test, states_df=None):
        """U-Net arrays; with states_df, the PINN states are added as extra input channels (matched on station, time)."""
        from unet import CH, build_arrays
        ch = list(CH)
        if states_df is not None:
            key = pd.MultiIndex.from_arrays([hg.station_id.values, pd.to_datetime(hg.ts).values])
            sk = pd.MultiIndex.from_arrays([states_df.station_id.values, pd.to_datetime(states_df.ts).values])
            hg = hg.copy()
            for c in pinn_physics.STATE_NAMES:
                hg[c] = pd.Series(states_df[c].values, index=sk).reindex(key).values
            ch += list(pinn_physics.STATE_NAMES)
        post = (1.0 if is_test else None) if self.regime_flag else 0.0
        A, di, uh = build_arrays(hg, st, post_value=post, ch=ch)
        return A, di, uh, len(ch)

    # ------------------------------------------------------------------ predict
    def predict(self, test_dir, external_dir=None):
        h = self._frame(test_dir, is_test=True)
        Xn, raw, _, _, _ = pinn_physics.prepare(h, self.stats_)
        sid = h.station_id.values
        p = np.mean([pinn_physics.states(m, Xn, raw, sid)[:, 0] for m in self.models_], axis=0)
        s = daily_sum(h, p)
        d = read_daily(test_dir)[["station_id", "date_j"]]
        out = d.merge(s, on=["station_id", "date_j"], how="left")
        if self.unet_ensemble:
            from unet import predict_unet
            hg, st = self._unet_grid(test_dir)
            if self.unet_pinn_states:
                ups = []
                for fm in self.fold_models_:   # states of each fold PINN (none of them saw the test stations)
                    S = pinn_physics.states(fm, Xn, raw, sid)
                    sdf = pd.DataFrame(S, columns=pinn_physics.STATE_NAMES)
                    sdf["station_id"], sdf["ts"] = h.station_id.values, h.ts.values
                    A, di, _, _ = self._unet_arrays(hg, st, is_test=True, states_df=sdf)
                    ups += [predict_unet(m, nm, A, di) for m, nm in self.unets_]
                    del A, S, sdf
                    gc.collect()
                up = np.mean(ups, axis=0)
            else:
                A, di, _, _ = self._unet_arrays(hg, st, is_test=True)
                up = np.mean([predict_unet(m, nm, A, di) for m, nm in self.unets_], axis=0)
            u = di[["station_id", "date"]].assign(u=up, date_j=di.date.dt.strftime("%Y-%m-%d"))[["station_id", "date_j", "u"]]
            out = out.merge(u, on=["station_id", "date_j"], how="left")
            out["pred"] = np.where(out.u.isna(), out.pred, (1 - self.unet_weight) * out.pred + self.unet_weight * out.u)
        out["dh"] = np.clip(out.pred.fillna(out.pred.median()), 0, 24)
        return out.rename(columns={"date_j": "date"})[["station_id", "date", "dh"]]
