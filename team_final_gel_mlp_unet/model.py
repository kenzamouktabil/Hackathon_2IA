"""Leaf wetness duration (dh): physics-informed recurrent network (PINN, with frost) -> MLP, averaged with a 1D U-Net.
No gradient boosting.

Pipeline
--------
1. Hourly frame (pinn_frame.py): range filtering, complete hourly grid, physical drivers (net radiation,
   clearness index, Penman-Monteith of a wet surface, dew point depressions, solar geometry), regime flag.
2. PINN (pinn_physics.py): a bidirectional GRU predicts the unmeasured physical states of the leaf (leaf-air
   temperature offset, cloud fraction, boundary layer, water film), which feed the leaf energy balance, the water
   film and the hygroscopic sorption recursions. Output: 11 hourly physical states incl. the wet probability.
   PINNs are trained out-of-fold (groups of stations): every training station gets the states of a PINN that
   never saw it, exactly like a test station.
3. [fault_filter] / [fault_em] Treatment of the faults of the wetness sensor in the TRAINING target:
   obvious runs removed + EM on the mixture  N(mu, sigma^2) + U(-24, 24)  of the daily out-of-fold residuals;
   each day is weighted by its posterior probability of being reliable.
4. [regime_flag] Sensor regime indicator (change of the wetness sensors in spring 2018), = 1 for the test years.
5. [daily_l1] The PINN loss also contains an L1 term on the daily sum of the hourly wet probabilities.
6. [pinn_mlp] The 11 hourly PINN states are summarised per day (mean / min / max, night means, sum of the wet
   probability, previous / next day) and, with the daily weather features, fed to an MLP trained with a weighted
   L1 loss (the metric). At test time the MLP is applied to the states of each fold PINN and averaged.
   Without pinn_mlp: PINN branch = sum of the hourly wet probabilities of PINNs trained on all stations.
7. [unet_ensemble] A 1D U-Net (72-h window -> 24 hourly wet probabilities, same EM weights) reads the weather
   series directly; final prediction = 50/50 average of the physics branch (PINN -> MLP) and the U-Net, two
   models whose errors are weakly correlated.
[sensor_physics] (team_pinnEM_v4) Two processes of the SENSOR in the PINN: frost (frozen film hardly conducts: ice
   phase, vapour pressure over ice, heat of fusion, loss of signal), plus two inputs: distance to the sea and a soluble
   deposit washed by rain (external coastline file, see external_data.md). The frost states also feed the MLP.
[unet_pinn_states] (default off) adds the PINN states as U-Net input channels (tested: no gain).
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


STATE_AGG = ["mean", "min", "max"]


def state_names(S):
    """Names of the PINN state columns (11, + 4 sensor states with sensor_physics)."""
    names = list(pinn_physics.STATE_NAMES)
    if S.shape[1] > len(names):
        names += list(pinn_physics.EXTRA_STATES)
    return names


def daily_state_table(keys, S):
    """Daily summary of the hourly PINN states. keys: DataFrame station_id, date_j, heure (same rows as S)."""
    names = state_names(S)
    df = pd.DataFrame(S, columns=names)
    df["station_id"], df["date_j"] = keys.station_id.values, keys.date_j.values
    hr = keys.heure.values
    night = (hr >= 19) | (hr <= 8)
    df["p05"] = (df.pinn_p > 0.5).astype(np.float32)
    g = df.groupby(["station_id", "date_j"])
    A = g[names].agg(STATE_AGG)
    A.columns = [f"{a}_{b}" for a, b in A.columns]
    A["pinn_sum"] = g.pinn_p.sum()
    A["pinn_n05"] = g.p05.sum()
    nc = ["pinn_p", "pinn_W", "pinn_dpl", "pinn_LE"]
    N = df[night].groupby(["station_id", "date_j"])[nc].mean()
    N.columns = [c + "_night" for c in nc]
    A = A.join(N).reset_index().sort_values(["station_id", "date_j"])
    gs = A.groupby("station_id")
    for c in ["pinn_sum", "pinn_W_mean"]:
        A[c + "_prev"] = gs[c].shift(1)
        A[c + "_next"] = gs[c].shift(-1)
    A["date"] = pd.to_datetime(A.date_j)
    return A.drop(columns="date_j")


def mlp_fit(X, y, w, seed=0, epochs=40, lr=2e-3, hidden=(256, 128), drop=0.1, bs=1024):
    """MLP regressor with a weighted L1 loss. Inputs: median imputation + standardisation (from training rows)."""
    import torch
    import torch.nn as nn
    dev = pinn_physics.DEVICE
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    med = np.nanmedian(X, 0)
    med = np.where(np.isnan(med), 0.0, med)
    Z = np.where(np.isnan(X), med, X)
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    A = torch.from_numpy(((Z - mu) / sd).astype(np.float32)).to(dev)
    yt = torch.from_numpy(y.astype(np.float32)).to(dev)
    wt = torch.from_numpy(w.astype(np.float32)).to(dev)
    layers, d = [], A.shape[1]
    for hd in hidden:
        layers += [nn.Linear(d, hd), nn.GELU(), nn.Dropout(drop)]
        d = hd
    net = nn.Sequential(*layers, nn.Linear(d, 1)).to(dev)
    nb = max(1, len(A) // bs)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * nb)
    for ep in range(epochs):
        perm = torch.from_numpy(rng.permutation(len(A))).to(dev)
        for b in range(nb):
            i = perm[b * bs:(b + 1) * bs]
            out = net(A[i]).squeeze(1)
            loss = ((out - yt[i]).abs() * wt[i]).sum() / wt[i].sum().clamp(min=1e-6)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    net.eval()
    return {"net": net.cpu(), "med": med, "mu": mu, "sd": sd}


def mlp_predict(m, X):
    import torch
    Z = np.where(np.isnan(X), m["med"], X)
    with torch.no_grad():
        return m["net"](torch.from_numpy(((Z - m["mu"]) / m["sd"]).astype(np.float32))).squeeze(1).numpy()


class Model:
    def __init__(self, fault_filter=True, fault_em=True, regime_flag=True, daily_l1=True, unet_ensemble=True,
                 pinn_mlp=True, sensor_physics=True, unet_pinn_states=False, epochs=24, oof_epochs=24, n_seeds=2, n_folds=5, lr=3e-3,
                 lam_d=0.05, mlp_seeds=3, mlp_epochs=40, unet_epochs=15, unet_seeds=3, unet_base=48, unet_bs=512,
                 unet_weight=0.5, seed=0):
        self.daily_l1, self.unet_ensemble, self.lam_d = daily_l1, unet_ensemble, lam_d
        self.unet_pinn_states = unet_pinn_states and unet_ensemble
        self.pinn_mlp, self.mlp_seeds, self.mlp_epochs = pinn_mlp, mlp_seeds, mlp_epochs
        self.sensor_physics = sensor_physics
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

    def _daily_weather(self, folder, is_test, hg_full):
        """Daily weather features (same as the feature study) + regime flag."""
        from feats import daily_features, hourly_daily_aggregates, read_daily as f_read_daily, read_stations
        d = f_read_daily(folder)
        X = daily_features(d, read_stations(folder), hourly_daily_aggregates(hg_full))
        if self.regime_flag:
            X["post"] = 1.0 if is_test else (X.date >= "2018-04-01").astype(float)
        else:
            X["post"] = 0.0
        return X

    def _mlp_matrix(self, W, keys, S):
        T = W.merge(daily_state_table(keys, S), on=["station_id", "date"], how="left")
        if self.mlp_cols_ is None:
            self.mlp_cols_ = [c for c in T.columns if c not in ("station_id", "date", "dh")]
        return T, T[self.mlp_cols_].values.astype(np.float32)

    # ------------------------------------------------------------------ fit
    def fit(self, train_dir, external_dir=None):
        t0 = time.time()
        self.coast_ = pinn_physics.read_coast(external_dir) if self.sensor_physics else None
        h = self._frame(train_dir, is_test=False)
        Xn, raw, y, valid, self.stats_ = pinn_physics.prepare(h, coast=self.coast_)
        sid = h.station_id.values
        hour = h.heure.values.astype(int) if self.daily_l1 else None
        lam_d = self.lam_d if self.daily_l1 else 0.0
        _log(f"hourly frame: {len(h)} hours, {h.station_id.nunique()} stations ({time.time() - t0:.0f} s); "
             f"device {pinn_physics.DEVICE}")
        d = read_daily(train_dir)[["station_id", "date_j", "dh"]]
        d = d[d.dh.notna()].reset_index(drop=True)
        wday = np.ones(len(d))
        keep_folds = self.unet_pinn_states or self.pinn_mlp

        # ---- 1. out-of-fold PINNs -> (a) residuals -> sensor-fault treatment, (b) leak-free physical states
        self.fold_models_ = []
        S_oof = None
        if self.fault_filter or keep_folds:
            stations = np.array(sorted(h.station_id.unique()))
            nf = int(max(2, min(self.n_folds, len(stations))))
            perm = np.random.RandomState(self.seed).permutation(stations)
            fold_of = {s: i % nf for i, s in enumerate(perm)}
            fold = h.station_id.map(fold_of).values
            S_oof = None
            for k in range(nf):
                t1 = time.time()
                tr, va = fold != k, np.where(fold == k)[0]
                m = pinn_physics.train(Xn[tr], raw[tr], y[tr], valid[tr], sid[tr], epochs=self.oof_epochs,
                                       lr=self.lr, seed=self.seed + k,
                                       hour=None if hour is None else hour[tr], lam_d=lam_d, ice=self.sensor_physics)
                Sk = pinn_physics.states(m, Xn[va], raw[va], sid[va])
                if S_oof is None:
                    S_oof = np.zeros((len(h), Sk.shape[1]), dtype=np.float32)
                S_oof[va] = Sk
                if keep_folds:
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

        # ---- 2. physics branch: either PINN states -> MLP, or PINNs trained on all stations (summed)
        self.models_ = []
        if not self.pinn_mlp:
            for k in range(self.n_seeds):
                t1 = time.time()
                m = pinn_physics.train(Xn, raw, y, valid, sid, epochs=self.epochs, lr=self.lr,
                                       seed=self.seed + 100 + k, w=hw, verbose=True, hour=hour, lam_d=lam_d,
                                       ice=self.sensor_physics)
                self.models_.append(m)
                _log(f"final PINN {k + 1}/{self.n_seeds}: {time.time() - t1:.0f} s")
        keys = h[["station_id", "date_j", "heure"]].reset_index(drop=True)
        states_df = None
        if self.unet_pinn_states:
            states_df = pd.DataFrame(S_oof, columns=state_names(S_oof))
            states_df["station_id"], states_df["ts"] = h.station_id.values, h.ts.values
        del Xn, raw, y, valid, h
        gc.collect()

        from feats import hourly_grid, read_hourly
        hg_full = hourly_grid(read_hourly(train_dir))
        self.mlps_ = []
        self.mlp_cols_ = None
        if self.pinn_mlp:
            t1 = time.time()
            W = self._daily_weather(train_dir, False, hg_full)
            T, M = self._mlp_matrix(W, keys, S_oof)
            dw = d.assign(date=pd.to_datetime(d.date_j), w=wday)
            T = T.merge(dw[["station_id", "date", "dh", "w"]], on=["station_id", "date"], how="left")
            ok = (T.dh.notna() & (T.w.fillna(0) > 0)).values
            for k in range(self.mlp_seeds):
                self.mlps_.append(mlp_fit(M[ok], T.dh.values[ok], T.w.values[ok], seed=self.seed + 50 + k,
                                          epochs=self.mlp_epochs))
            _log(f"MLP on PINN states: {len(self.mlp_cols_)} inputs, {ok.sum()} days, {self.mlp_seeds} seeds "
                 f"({time.time() - t1:.0f} s)")
            del W, T, M
        del S_oof, keys
        gc.collect()

        # ---- 3. 1D U-Net, second member of the ensemble (same EM weights)
        if self.unet_ensemble:
            from unet import CH, train_unet
            hg = hg_full[["station_id", "ts", "date", "heure", "h"] + CH].copy()
            del hg_full
            gc.collect()
            st = self._stations(train_dir)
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

    def _stations(self, folder):
        from feats import read_stations
        return read_stations(folder)

    def _unet_arrays(self, hg, st, is_test, states_df=None):
        """U-Net arrays; with states_df, the PINN states are added as extra input channels (matched on station, time)."""
        from unet import CH, build_arrays
        ch = list(CH)
        if states_df is not None:
            key = pd.MultiIndex.from_arrays([hg.station_id.values, pd.to_datetime(hg.ts).values])
            sk = pd.MultiIndex.from_arrays([states_df.station_id.values, pd.to_datetime(states_df.ts).values])
            hg = hg.copy()
            scols = [c for c in states_df.columns if c not in ("station_id", "ts")]
            for c in scols:
                hg[c] = pd.Series(states_df[c].values, index=sk).reindex(key).values
            ch += scols
        post = (1.0 if is_test else None) if self.regime_flag else 0.0
        A, di, uh = build_arrays(hg, st, post_value=post, ch=ch)
        return A, di, uh, len(ch)

    # ------------------------------------------------------------------ predict
    def predict(self, test_dir, external_dir=None):
        h = self._frame(test_dir, is_test=True)
        Xn, raw, _, _, _ = pinn_physics.prepare(h, self.stats_, coast=self.coast_)
        sid = h.station_id.values
        keys = h[["station_id", "date_j", "heure"]].reset_index(drop=True)
        d = read_daily(test_dir)[["station_id", "date_j"]]
        from feats import hourly_grid, read_hourly
        hg_full = hourly_grid(read_hourly(test_dir))
        fold_states = [pinn_physics.states(fm, Xn, raw, sid) for fm in self.fold_models_] if self.fold_models_ else []
        if self.pinn_mlp:
            W = self._daily_weather(test_dir, True, hg_full)
            ps = []
            for S in fold_states:   # states of each fold PINN (none of them saw the test stations)
                T, M = self._mlp_matrix(W, keys, S)
                ps.append(np.mean([mlp_predict(m, M) for m in self.mlps_], axis=0))
            s = T[["station_id", "date"]].assign(pred=np.clip(np.mean(ps, axis=0), 0, 24))
            s["date_j"] = s.date.dt.strftime("%Y-%m-%d")
            s = s[["station_id", "date_j", "pred"]]
            del W, T, M
        else:
            p = np.mean([pinn_physics.states(m, Xn, raw, sid)[:, 0] for m in self.models_], axis=0)
            s = daily_sum(h, p)
        out = d.merge(s, on=["station_id", "date_j"], how="left")
        out["u"] = np.nan
        if self.unet_ensemble:
            from unet import CH, predict_unet
            hg = hg_full[["station_id", "ts", "date", "heure", "h"] + CH].copy()
            st = self._stations(test_dir)
            if self.unet_pinn_states:
                ups = []
                for S in fold_states:
                    sdf = pd.DataFrame(S, columns=state_names(S))
                    sdf["station_id"], sdf["ts"] = h.station_id.values, h.ts.values
                    A, di, _, _ = self._unet_arrays(hg, st, is_test=True, states_df=sdf)
                    ups += [predict_unet(m, nm, A, di) for m, nm in self.unets_]
                    del A, sdf
                    gc.collect()
                up = np.mean(ups, axis=0)
            else:
                A, di, _, _ = self._unet_arrays(hg, st, is_test=True)
                up = np.mean([predict_unet(m, nm, A, di) for m, nm in self.unets_], axis=0)
            u = di[["station_id", "date"]].assign(u=up, date_j=di.date.dt.strftime("%Y-%m-%d"))[["station_id", "date_j", "u"]]
            out = out.drop(columns="u").merge(u, on=["station_id", "date_j"], how="left")
            out["pred_final"] = np.where(out.u.isna(), out.pred,
                                         (1 - self.unet_weight) * out.pred + self.unet_weight * out.u)
        else:
            out["pred_final"] = out.pred
        out["dh"] = np.clip(out.pred_final.fillna(out.pred_final.median()), 0, 24)
        out = out.rename(columns={"date_j": "date"})
        # branch outputs kept for the validation script (weights of the average tested without retraining)
        self.branches_ = out[["station_id", "date"]].assign(physics=out.pred.values, unet=out.u.values)
        return out[["station_id", "date", "dh"]]
