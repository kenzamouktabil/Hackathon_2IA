"""Leaf wetness duration (dh): physics-informed recurrent network (PINN) of the leaf and of its sensor, averaged
with a 1D U-Net. No gradient boosting.

BASE ARCHITECTURE
-----------------
PINN (pinn_physics.py): a bidirectional GRU predicts the unmeasured physical states of the leaf (leaf-air temperature
offset, cloud fraction, boundary layer, initial water film), which drive the leaf energy balance, the water film and the
hygroscopic sorption recursions. The final prediction is the 50/50 average of the PINNs (n_seeds) and of 1D U-Nets
(72-h window -> 24 hourly wet probabilities).

ORIGINAL CONTRIBUTIONS (boolean constructor parameters, True by default)
------------------------------------------------------------------------
physics_informed   The introduction of PHYSICS into the model, in all its forms:
                   - a physics-informed recurrent model (PINN) as a member of the ensemble: physical equations inside
                     the network (leaf energy balance with its residual in the loss, water film and hygroscopic
                     sorption recursions, cloud prior);
                   - physics of the SENSOR: frost (ice phase, vapour pressure over ice, heat of fusion, measurement
                     equation p = p_wet * (1 - kappa * f)) + distance to the sea and soluble deposit (external file);
                   - derived physical inputs, for the PINN and for the U-Net (dew point and its depressions, vapour
                     pressure deficit, net radiation, Penman-Monteith flux of a wet surface, solar elevation, clearness
                     index, 50 cm / 2 m temperature difference).
                   False: purely data-driven model = U-Nets alone on the raw measurements (temperature, humidity,
                   rain, radiation, wind, 50 cm temperature, rain accumulations, time since rain, humid-run length),
                   no PINN, no GRU, no coastline data; the EM reference comes from 5 out-of-fold U-Nets.
fault_em           Treatment of the faults of the wetness sensor in the TRAINING target: PINNs trained out-of-fold
                   (groups of stations) give "what the weather implies"; obvious runs are removed (dead sensor at 0 h
                   for >= 7 days, stuck at 24 h) and every other day is weighted by its posterior probability of being
                   reliable, from EM on the mixture  N(mu, sigma^2) + U(-24, 24)  of the daily out-of-fold residuals.
                   False: classical quality control instead, fixed thresholds on the 21-day measured / predicted ratio.

ANALYSIS OPTION (not a contribution)
------------------------------------
pinn_mode="gru"    keeps the ensemble but replaces the PINN by a plain GRU on the raw measurements (no equation, no
                   physical term in the loss), with the full U-Net: isolates the effect of the physics INSIDE the
                   recurrent network from the effect of having a second model.

FIXED PARTS OF THE PIPELINE (always on, not contributions)
---------------------------------------------------------
- sensor regime indicator discovered in the data: network-wide change of the wetness sensors in spring 2018
  (dh / hours at RH >= 90 % jumps from 0.63 to 0.96); input of the PINN and of the U-Net, = 1 for the test years;
- hourly frame (pinn_frame.py): physical-range filtering, complete hourly grid (the derived physical variables it
  computes are inputs of the PINN only with physics_informed);
- PINN loss with an L1 term on the daily sums (the metric), training windows aligned on whole days;
- 50/50 average with the U-Net, trained with the same fault weights.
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
    def __init__(self, physics_informed=True, fault_em=True, pinn_mode="physics",
                 epochs=24, oof_epochs=8, n_seeds=3, n_folds=5, lr=3e-3, lam_d=0.05,
                 unet_epochs=15, unet_seeds=3, unet_base=48, unet_bs=512, unet_weight=0.5, seed=0):
        # the two original contributions
        self.physics_informed = physics_informed
        self.fault_em = fault_em
        # analysis option: "physics" (PINN) or "gru" (plain GRU on raw measurements, U-Net unchanged)
        self.pinn_mode = pinn_mode
        self.use_pinn = physics_informed                           # recurrent member of the ensemble
        physical = physics_informed and pinn_mode == "physics"     # physics inside the recurrent member
        self.pinn_physical = physical
        self.sensor_physics = physical                             # frost + coastline inputs
        self.in_cols_ = None if physical else pinn_physics.RAW_COLS
        from unet import RAW_CH
        self.unet_ch_ = None if physics_informed else RAW_CH      # U-Net inputs without physical variables
        # fixed parts of the pipeline (always on)
        self.fault_filter = True        # out-of-fold PINNs + fault treatment of the training target (EM or thresholds)
        self.regime_flag = True         # 2018 sensor regime indicator
        self.daily_l1 = True            # daily L1 term in the PINN loss
        self.unet_ensemble = True       # 50/50 average with the U-Net
        # hyper-parameters
        self.lam_d = lam_d
        self.unet_epochs, self.unet_seeds, self.unet_base = unet_epochs, unet_seeds, unet_base
        self.unet_bs, self.unet_weight = unet_bs, unet_weight
        self.epochs, self.oof_epochs, self.n_seeds = epochs, oof_epochs, n_seeds
        self.n_folds, self.lr, self.seed = n_folds, lr, seed

    def _frame(self, folder, is_test):
        h = pinn_frame(folder, post_value=(1.0 if is_test else None) if self.regime_flag else 0.0)
        return h

    # ------------------------------------------------------------------ fit
    def fit(self, train_dir, external_dir=None):
        t0 = time.time()
        self.coast_ = pinn_physics.read_coast(external_dir) if self.sensor_physics else None
        d = read_daily(train_dir)[["station_id", "date_j", "dh"]]
        d = d[d.dh.notna()].reset_index(drop=True)
        wday = np.ones(len(d))
        if self.use_pinn:
            h = self._frame(train_dir, is_test=False)
            Xn, raw, y, valid, self.stats_ = pinn_physics.prepare(h, coast=self.coast_, cols=self.in_cols_)
            sid = h.station_id.values
            hour = h.heure.values.astype(int) if self.daily_l1 else None
            lam_d = self.lam_d if self.daily_l1 else 0.0
            _log(f"hourly frame: {len(h)} hours, {h.station_id.nunique()} stations ({time.time() - t0:.0f} s); "
                 f"device {pinn_physics.DEVICE}")

        # ---- 1. out-of-fold reference models -> residuals -> sensor-fault treatment
        if self.use_pinn:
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
                                       lr=self.lr, seed=self.seed + k,
                                       hour=None if hour is None else hour[tr], lam_d=lam_d, ice=self.sensor_physics,
                                       physics=self.pinn_physical)
                p_oof[va] = pinn_physics.states(m, Xn[va], raw[va], sid[va])[:, 0]
                del m
                gc.collect()
                _log(f"out-of-fold PINN {k + 1}/{nf}: {time.time() - t1:.0f} s")
            dd = d.merge(daily_sum(h, p_oof), on=["station_id", "date_j"], how="left")
        else:
            dd = d.merge(self._unet_oof(train_dir, d), on=["station_id", "date_j"], how="left")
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

        # ---- 2. final PINNs on all training stations
        self.models_ = []
        if self.use_pinn:
            # hourly weight = weight of its day (0 = excluded); unlabelled hours are masked anyway
            wset = pd.Series(wday, index=pd.MultiIndex.from_frame(d[["station_id", "date_j"]]))
            hw = wset.reindex(pd.MultiIndex.from_frame(h[["station_id", "date_j"]])).fillna(0.0).values.astype("float32")
            for k in range(self.n_seeds):
                t1 = time.time()
                m = pinn_physics.train(Xn, raw, y, valid, sid, epochs=self.epochs, lr=self.lr,
                                       seed=self.seed + 100 + k, w=hw, verbose=True, hour=hour, lam_d=lam_d,
                                       ice=self.sensor_physics, physics=self.pinn_physical)
                self.models_.append(m)
                _log(f"final PINN {k + 1}/{self.n_seeds}: {time.time() - t1:.0f} s")
            del Xn, raw, y, valid, h
            gc.collect()

        # ---- 3. 1D U-Net, second member of the ensemble (same fault weights)
        from unet import train_unet
        A, di, uh = self._unet_arrays(train_dir, is_test=False)
        dw = d.assign(date=pd.to_datetime(d.date_j), w=wday)
        wset = pd.Series(dw.w.values, index=pd.MultiIndex.from_frame(dw[["station_id", "date"]]))
        uw = wset.reindex(pd.MultiIndex.from_frame(di[["station_id", "date"]])).fillna(0.0).values
        mk = uw > 0
        self.unets_ = []
        for k in range(self.unet_seeds):
            t1 = time.time()
            self.unets_.append(train_unet(A, di, uh, mk, weights=uw[mk], epochs=self.unet_epochs,
                                          bs=self.unet_bs, base=self.unet_base, seed=self.seed + 7 + k,
                                          nc=None if self.unet_ch_ is None else len(self.unet_ch_)))
            _log(f"U-Net {k + 1}/{self.unet_seeds}: {time.time() - t1:.0f} s")
        del A, di, uh
        gc.collect()
        _log(f"fit done in {time.time() - t0:.0f} s")
        return self

    def _unet_oof(self, train_dir, d):
        """Without physics: daily out-of-fold predictions of U-Nets (groups of stations), reference of the EM."""
        from unet import predict_unet, train_unet
        A, di, uh = self._unet_arrays(train_dir, is_test=False)
        dj = di.date.dt.strftime("%Y-%m-%d").values
        lab = pd.MultiIndex.from_arrays([di.station_id.values, dj]).isin(
            pd.MultiIndex.from_frame(d[["station_id", "date_j"]]))
        stations = np.array(sorted(di.station_id.unique()))
        nf = int(max(2, min(self.n_folds, len(stations))))
        perm = np.random.RandomState(self.seed).permutation(stations)
        fold = di.station_id.map({s: i % nf for i, s in enumerate(perm)}).values
        p = np.full(len(di), np.nan, dtype=np.float32)
        nc = None if self.unet_ch_ is None else len(self.unet_ch_)
        for k in range(nf):
            t1 = time.time()
            m, nm = train_unet(A, di, uh, lab & (fold != k), epochs=self.unet_epochs, bs=self.unet_bs,
                               base=self.unet_base, seed=self.seed + k, nc=nc, verbose=False)
            sel = fold == k
            p[sel] = predict_unet(m, nm, A, di, mask=sel)
            del m
            gc.collect()
            _log(f"out-of-fold U-Net {k + 1}/{nf}: {time.time() - t1:.0f} s")
        del A, uh
        gc.collect()
        return pd.DataFrame({"station_id": di.station_id.values, "date_j": dj, "pred": p})

    def _unet_arrays(self, folder, is_test):
        from feats import hourly_grid, read_hourly, read_stations
        from unet import CH, build_arrays
        st = read_stations(folder)
        hg = hourly_grid(read_hourly(folder))
        post = (1.0 if is_test else None) if self.regime_flag else 0.0
        ch = CH if self.unet_ch_ is None else self.unet_ch_
        out = build_arrays(hg[["station_id", "ts", "date", "heure", "h"] + ch], st, post_value=post, ch=ch)
        del hg
        gc.collect()
        return out

    # ------------------------------------------------------------------ predict
    def predict(self, test_dir, external_dir=None):
        d = read_daily(test_dir)[["station_id", "date_j"]]
        if self.use_pinn:
            h = self._frame(test_dir, is_test=True)
            Xn, raw, _, _, _ = pinn_physics.prepare(h, self.stats_, coast=self.coast_, cols=self.in_cols_)
            sid = h.station_id.values
            p = np.mean([pinn_physics.states(m, Xn, raw, sid)[:, 0] for m in self.models_], axis=0)
            out = d.merge(daily_sum(h, p), on=["station_id", "date_j"], how="left")
        else:
            out = d.assign(pred=np.nan)
        from unet import predict_unet
        A, di, _ = self._unet_arrays(test_dir, is_test=True)
        up = np.mean([predict_unet(m, nm, A, di) for m, nm in self.unets_], axis=0)
        u = di[["station_id", "date"]].assign(u=up, date_j=di.date.dt.strftime("%Y-%m-%d"))[["station_id", "date_j", "u"]]
        out = out.merge(u, on=["station_id", "date_j"], how="left")
        if self.use_pinn:
            out["pred"] = np.where(out.u.isna(), out.pred, (1 - self.unet_weight) * out.pred + self.unet_weight * out.u)
        else:
            out["pred"] = out.u                                    # U-Nets alone (model without physics)
        out["dh"] = np.clip(out.pred.fillna(out.pred.median()), 0, 24)
        return out.rename(columns={"date_j": "date"})[["station_id", "date", "dh"]]
