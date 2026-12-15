"""Leaf wetness duration (dh) — Hackathon 2026 IMT Mines Alès / INRAE.

Pipeline
--------
1. Physically motivated features from the daily AND hourly series (dew point, dew point depression at
   2 m and at 50 cm, hours above RH thresholds, rain persistence, radiative cooling, previous/next day).
2. [hourly_stack]   An hourly model predicts the probability that the leaf is wet during each hour
   (cross-entropy on the hourly wetness fraction h). Its daily sum is fed, out-of-fold, to the daily model.
3. [fault_filter]   Automatic detection of sensor faults in the training target (dead sensor reading 0 h for
   weeks, stuck sensor, drifting periods) from out-of-fold residuals; flagged days are removed from training.
4. [physics_pm]     Physics-informed feature: hourly Penman-Monteith water balance of the wetness sensor
   (dew deposition / evaporation / rain interception), parameters calibrated on the training stations.
5. [unet_ensemble]  A 1D U-Net segments the hourly series (72-h window) into wet/dry hours; its daily sum is
   averaged with the gradient-boosting prediction (heterogeneous ensemble: tabular trees + temporal CNN).
6. [adaptive_rh]    Station-adaptive humidity: the saturation level of each humidity probe is estimated
   from a rolling window of its own inputs, and RH is expressed relative to it.
7. [regime_flag]    Sensor regime indicator (network-wide change of the wetness sensors in spring 2018);
   predictions are made in the current regime.
Daily model: ensemble of LightGBM regressors with L1 loss (the metric is the MAE).
All cross-validation is grouped by station, because test stations are unseen.
"""
import gc
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import simulate  # noqa: E402
from feats import (daily_features, hourly_daily_aggregates, hourly_grid, hourly_model_features,  # noqa: E402
                   read_daily, read_hourly, read_stations)

REGIME_DATE = pd.Timestamp("2018-04-01")
N_FOLDS = 5


def _log(*a):
    print("[model]", *a, flush=True)


def fault_flags(df, pred, win=21, lo=0.35, hi=2.5, zrun=7):
    """Flag training days whose measured dh is inconsistent with the weather (sensor fault).

    - rolling (21-day, centred) ratio of measured to predicted wetness below lo or above hi;
    - runs of >= zrun days at exactly 0 h while the model expects >= 1.5 h/day;
    - runs of >= 5 days stuck at 24 h while the model expects < 14 h/day.
    """
    d = pd.DataFrame({"s": df.station_id.values, "date": df.date.values, "y": df.dh.values, "p": pred},
                     index=df.index).sort_values(["s", "date"])
    g = d.groupby("s")
    so = g.y.transform(lambda x: x.rolling(win, center=True, min_periods=win // 2).sum())
    sp = g.p.transform(lambda x: x.rolling(win, center=True, min_periods=win // 2).sum())
    r = (so + win * 0.25) / (sp + win * 0.25)
    bad = (r < lo) | (r > hi)
    z = d.y <= 0.05
    rid = (z != z.groupby(d.s).shift()).cumsum()
    rl = z.groupby(rid).transform("size")
    rp = d.p.groupby(rid).transform("sum")
    bad |= z & (rl >= zrun) & (rp >= rl * 1.5)
    f = d.y >= 23.9
    rid = (f != f.groupby(d.s).shift()).cumsum()
    fl = f.groupby(rid).transform("size")
    fp = d.p.groupby(rid).transform("mean")
    bad |= f & (fl >= 5) & (fp < 14)
    return bad.reindex(df.index).fillna(False).values.astype(bool)


def adaptive_rh_features(X):
    X = X.sort_values(["station_id", "date"])
    g = X.groupby("station_id", sort=False)
    X["ux_sat31"] = g.ux.transform(lambda s: s.rolling(31, center=True, min_periods=5).quantile(0.8))
    X["ux_rel31"] = X.ux - X.ux_sat31
    X["um_rel31"] = X.um - X.ux_sat31
    return X.sort_index()


class Model:
    def __init__(self, hourly_stack=True, fault_filter=True, unet_ensemble=True, physics_pm=True,
                 adaptive_rh=True, regime_flag=True,
                 # defaults = final configuration for the T4 container (organisers re-run with the defaults)
                 n_seeds=5, daily_rounds=1200, daily_lr=0.03, hourly_frac=0.5, hourly_rounds=400,
                 unet_epochs=15, unet_seeds=3, unet_base=48, unet_bs=512, unet_lr=2e-3, unet_lam=0.05,
                 unet_weight=0.5, seed=0):
        self.unet_base, self.unet_lr, self.unet_bs, self.unet_lam = unet_base, unet_lr, unet_bs, unet_lam
        self.DAILY_ROUNDS, self.daily_lr, self.HOURLY_ROUNDS = daily_rounds, daily_lr, hourly_rounds
        self.unet_ensemble = unet_ensemble
        self.physics_pm = physics_pm
        self.unet_epochs = unet_epochs
        self.unet_seeds = unet_seeds
        self.unet_weight = unet_weight
        self.hourly_stack = hourly_stack
        self.fault_filter = fault_filter
        self.adaptive_rh = adaptive_rh
        self.regime_flag = regime_flag
        self.n_seeds = n_seeds
        self.hourly_frac = hourly_frac
        self.seed = seed

    # ------------------------------------------------------------------ parameters
    def _daily_params(self, seed):
        return dict(objective="l1", learning_rate=self.daily_lr, num_leaves=63, min_data_in_leaf=100,
                    feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                    verbose=-1, num_threads=int(os.environ.get("N_THREADS", 8)), seed=seed)

    def _hourly_params(self, seed):
        return dict(objective="cross_entropy", learning_rate=0.1, num_leaves=127, min_data_in_leaf=200,
                    feature_fraction=0.7, bagging_fraction=0.5, bagging_freq=1, verbose=-1,
                    num_threads=int(os.environ.get("N_THREADS", 8)), seed=seed)

    DAILY_ROUNDS = 800
    HOURLY_ROUNDS = 300

    # ------------------------------------------------------------------ data preparation
    PM_PARAMS = dict(rn_scale=0.3, wmax=0.3, dew_eff=1.0)  # calibrated on the training stations (grid search)

    def _prepare(self, folder, is_test=False):
        st = read_stations(folder)
        d = read_daily(folder)
        h = read_hourly(folder)
        hg = hourly_grid(h)
        del h
        gc.collect()
        for c in hg.columns:
            if hg[c].dtype == "float64":
                hg[c] = hg[c].astype("float32")
        hagg = hourly_daily_aggregates(hg)
        X = daily_features(d, st, hagg)
        if "dh" in d:
            X = X.merge(d[["station_id", "date", "dh"]], on=["station_id", "date"], how="left")
        if self.adaptive_rh:
            X = adaptive_rh_features(X)
        if self.physics_pm:
            pm = simulate(hg[["station_id", "ts", "date", "heure", "t", "u", "rr", "rg", "vt"]], st, **self.PM_PARAMS)
            X = X.merge(pm, on=["station_id", "date"], how="left")
        X = X.reset_index(drop=True)
        self._unet_data = None
        if self.unet_ensemble:
            from unet import CH, build_arrays
            post = (1.0 if is_test else None) if self.regime_flag else 0.0
            self._unet_data = build_arrays(hg[["station_id", "ts", "date", "heure", "h"] + CH], st, post_value=post)
        F = hourly_model_features(hg, st)
        hkeys = hg[["station_id", "date"]].copy()
        hy = hg["h"].values.astype("float32") if "h" in hg else None
        hok = hg["u"].notna().values
        del hg
        gc.collect()
        return X, F, hkeys, hy, hok

    def _hourly_sum(self, model, F, hkeys, mask=None):
        idx = np.arange(len(F)) if mask is None else np.where(mask)[0]
        p = np.empty(len(idx), dtype="float32")
        for a in range(0, len(idx), 500_000):
            p[a:a + 500_000] = model.predict(F.values[idx[a:a + 500_000]])
        df = pd.DataFrame({"station_id": hkeys.station_id.values[idx], "date": hkeys.date.values[idx], "p": p})
        s = df.groupby(["station_id", "date"]).p.agg(["sum", "count"]).reset_index()
        s.loc[s["count"] < 20, "sum"] = np.nan
        return s.rename(columns={"sum": "hsum"})[["station_id", "date", "hsum"]]

    def _fit_hourly(self, F, y, rows, seed):
        rng = np.random.RandomState(seed)
        rows = rows[rng.rand(len(rows)) < self.hourly_frac]
        ds = lgb.Dataset(F.values[rows], np.clip(y[rows], 0, 1), feature_name=list(F.columns),
                         free_raw_data=True)
        m = lgb.train(self._hourly_params(seed), ds, num_boost_round=self.HOURLY_ROUNDS)
        del ds
        gc.collect()
        return m

    def _daily_feats(self, X):
        drop = {"station_id", "date", "dh", "fold", "hsum"}
        cols = [c for c in X.columns if c not in drop]
        if not self.regime_flag:
            cols = [c for c in cols if c != "post"]
        if self.hourly_stack:
            cols = cols + ["hsum"]
        return cols

    def _fit_daily(self, X, cols, seeds):
        return [lgb.train(self._daily_params(s), lgb.Dataset(X[cols], X.dh), num_boost_round=self.DAILY_ROUNDS)
                for s in seeds]

    # ------------------------------------------------------------------ fit
    def fit(self, train_dir, external_dir=None):
        X, F, hkeys, hy, hok = self._prepare(train_dir)
        if self.regime_flag:
            X["post"] = (X.date >= REGIME_DATE).astype(float)
            F["post"] = (hkeys.date >= REGIME_DATE).values.astype("float32")
        stations = np.array(sorted(X.station_id.unique()))
        perm = np.random.RandomState(self.seed).permutation(stations)
        nf = min(N_FOLDS, len(stations))
        folds = {s: i % nf for i, s in enumerate(perm)}
        X["fold"] = X.station_id.map(folds).values
        hfold = hkeys.station_id.map(folds).values
        lab = X.dh.notna().values

        # ---- 1. sensor-fault detection on the training target
        bad = np.zeros(len(X), bool)
        if self.fault_filter:
            cols0 = [c for c in self._daily_feats(X) if c != "hsum"]
            oof = np.full(len(X), np.nan)
            p = self._daily_params(self.seed)
            p["learning_rate"] = 0.08
            for f in range(nf):
                tr = lab & (X.fold.values != f)
                te = lab & (X.fold.values == f)
                m = lgb.train(p, lgb.Dataset(X.loc[tr, cols0], X.dh[tr]), num_boost_round=400)
                oof[te] = np.clip(m.predict(X.loc[te, cols0]), 0, 24)
            bad[lab] = fault_flags(X[lab], oof[lab])
            _log(f"fault filter: {bad[lab].mean():.1%} of labelled training days excluded")
        self.n_flagged_ = int(bad.sum())
        keep_day = lab & ~bad

        # ---- 2. hourly wetness model, out-of-fold daily sums for stacking
        if self.hourly_stack:
            badset = pd.Series(bad, index=pd.MultiIndex.from_frame(X[["station_id", "date"]]))
            hbad = badset.reindex(pd.MultiIndex.from_frame(hkeys)).fillna(False).values.astype(bool)
            hrows_ok = hok & ~np.isnan(hy) & ~hbad
            parts = []
            for f in range(nf):
                m = self._fit_hourly(F, hy, np.where(hrows_ok & (hfold != f))[0], self.seed + f)
                parts.append(self._hourly_sum(m, F, hkeys, hfold == f))
                del m
                gc.collect()
                _log(f"hourly OOF fold {f} done")
            X = X.merge(pd.concat(parts), on=["station_id", "date"], how="left")
            self.hourly_model_ = self._fit_hourly(F, hy, np.where(hrows_ok)[0], self.seed + 99)
        del F, hkeys
        gc.collect()

        # ---- 3. daily model (ensemble of seeds), trained on clean labelled days
        self.cols_ = self._daily_feats(X)
        T = X[keep_day]
        self.daily_models_ = self._fit_daily(T, self.cols_, [self.seed + 100 + k for k in range(self.n_seeds)])
        _log(f"daily models trained on {len(T)} days, {len(self.cols_)} features")

        # ---- 4. 1D U-Net on the hourly series (second member of the ensemble)
        if self.unet_ensemble:
            from unet import train_unet
            A, di, uh = self._unet_data
            ok = pd.Series(keep_day, index=pd.MultiIndex.from_frame(X[["station_id", "date"]]))
            m = ok.reindex(pd.MultiIndex.from_frame(di[["station_id", "date"]])).fillna(False).values.astype(bool)
            self.unets_ = [train_unet(A, di, uh, m, epochs=self.unet_epochs, bs=self.unet_bs, lr=self.unet_lr,
                                      lam=self.unet_lam, base=self.unet_base, seed=self.seed + 7 + k, verbose=True)
                           for k in range(self.unet_seeds)]
            _log(f"U-Net trained on {m.sum()} days")
        self._unet_data = None
        return self

    # ------------------------------------------------------------------ predict
    def predict(self, test_dir, external_dir=None):
        X, F, hkeys, _, _ = self._prepare(test_dir, is_test=True)
        if self.regime_flag:
            X["post"] = 1.0
            F["post"] = np.float32(1.0)
        if self.hourly_stack:
            X = X.merge(self._hourly_sum(self.hourly_model_, F, hkeys), on=["station_id", "date"], how="left")
        del F
        gc.collect()
        pred = np.mean([m.predict(X[self.cols_]) for m in self.daily_models_], axis=0)
        if self.unet_ensemble:
            from unet import predict_unet
            A, di, _ = self._unet_data
            up = np.mean([predict_unet(m, nm, A, di) for m, nm in self.unets_], axis=0)
            u = X[["station_id", "date"]].merge(di[["station_id", "date"]].assign(u=up), on=["station_id", "date"],
                                                 how="left").u.values
            pred = np.where(np.isnan(u), pred, (1 - self.unet_weight) * pred + self.unet_weight * u)
            self._unet_data = None
        out = pd.DataFrame({"station_id": X.station_id.astype(str).values,
                            "date": X.date.dt.strftime("%Y-%m-%d").values,
                            "dh": np.clip(pred, 0, 24)})
        # restrict to the station-days of test_dir/daily
        d = read_daily(test_dir)[["station_id", "date_j"]].rename(columns={"date_j": "date"})
        out = d.merge(out, on=["station_id", "date"], how="left")
        out["dh"] = out.dh.fillna(out.dh.median() if out.dh.notna().any() else 6.0)
        return out[["station_id", "date", "dh"]]
