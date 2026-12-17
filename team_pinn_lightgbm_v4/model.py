"""Leaf wetness duration (dh, hours/day) at unseen stations.

Pipeline
--------
1. hourly model (LightGBM, cross-entropy objective) predicts the fraction of each hour with a wet leaf,
   from hourly weather. Station-grouped 5-fold out-of-fold predictions are produced during fit;
2. hourly predictions are summed into a daily expected duration;
3. a daily L1 model (MAE is the metric) recalibrates that sum (median-type correction);
4. a daily-only L1 model on the daily variables is the fallback for days without usable hourly data.

Contributions (boolean parameters, True by default, each can be switched off for the ablation):
    physics_features   dew point, vapour pressure deficit, solar geometry / clear-sky index, FAO-56 net
                       radiation, Penman-Monteith flux of a wet surface (rs = 0, negative = condensation)
                       and three water-film reservoir simulations driven by rain and that flux
    context_features   lags / leads / rolling means of humidity, dew-point depression, wind, rain memory
    hourly_model       use the hourly measurements (otherwise the daily-only model is the whole model)
    recalibration      daily L1 recalibration of the summed hourly predictions (otherwise the raw sum)
    pinn_features      physics-informed recurrent network of the leaf (pinn_physics.py): leaf energy balance as a
                       residual in its loss, water film and hygroscopic sorption as exact recursions. Its latent
                       physical states (leaf temperature offset, leaf dew-point depression, humidity at the leaf,
                       cloud fraction, film and sorption water, latent and sensible heat, leaf net radiation) and its
                       own wet probability are added to the features of the hourly model. They are computed
                       out-of-fold on the same station folds: the states of a training row always come from a PINN
                       that was not trained on that row's station. At prediction time, the hourly models are applied
                       with the states of each fold PINN and the predictions are averaged.
                       The PINN is exactly the PINN of team_pinnEM_v4: complete hourly grid (pinn_frame.py), daily L1
                       term on whole days, EM weights, regime flag; its states are matched to the hourly rows.
    sensor_physics     two processes of the SENSOR in the PINN (as in team_pinnEM_v4): frost (frozen film hardly
                       conducts: ice phase, vapour pressure over ice, heat of fusion, loss of signal), plus two inputs,
                       the distance to the sea and a soluble deposit washed by rain (external coastline file, see
                       external_data.md). Off = PINN without the sensor processes.
    clean_labels       removes unreliable leaf-wetness labels of the TRAINING data before any training (the subject
                       allows discarding unreliable training data; the test data are never touched):
                       - hourly h outside [0, 1]; hours of days whose daily dh was removed by the INRAE filter;
                         days whose daily dh and summed hourly h disagree by more than 2 h (complete days);
                       - "dead" sensor: runs of h = 0 lasting >= 48 h during which it rained >= 0.5 mm/h for
                         at least 4 hours (a working sensor is wet under rain);
                       - "stuck wet" sensor: runs of h = 1 lasting >= 24 h containing >= 6 sunny dry hours
                         (RH < 70 % and global radiation > 100 J/cm2 in the hour).
                       Flagged hours lose their label h; days with >= 12 flagged hours lose their label dh.
                       - sensor drift: station-months whose mean measured wetness is below 1/4 or above 4 times
                         that of a daily reference model trained without the station (station folds, out-of-fold)
                         lose all their labels.
"""
import glob
import os
import time

import numpy as np
import pandas as pd
import lightgbm as lgb

import pinn_physics
from pinn_frame import pinn_frame

DAILY_INPUTS = ["tm", "tn", "tx", "um", "un", "ux", "u4", "u8", "u9", "rr", "rrx", "rg", "par", "v", "vx",
                "i1n", "i1x", "i5m", "i5n", "i5x", "s1n", "s1x", "s5m", "etpp", "altitude", "longitude", "latitude"]
BUCKETS = [(0.2, 0.8, 1.0, 1.0), (0.1, 1.0, 3.0, 0.6), (0.3, 0.5, 0.5, 1.5)]   # (Wmax mm, rain capture, condensation eff., evaporation eff.)


# ----------------------------------------------------------------------------------------------- reading
def _read(folder, kind):
    files = sorted(glob.glob(os.path.join(folder, kind, "*.csv")))
    return pd.concat([pd.read_csv(f, dtype={"station_id": str}) for f in files], ignore_index=True)


def _stations(folder):
    return pd.read_csv(os.path.join(folder, "stations.csv"), dtype={"station_id": str})[
        ["station_id", "altitude", "longitude", "latitude"]]


def read_daily(folder):
    return _read(folder, "daily").merge(_stations(folder), on="station_id", how="left")


# ------------------------------------------------------------------------------------- physics helpers
def _sat_vp(t):                                           # kPa
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def _solar(date, hour_mid, lat, lon):
    """sine of the solar elevation; hour_mid = decimal UTC hour at the middle of the hour."""
    doy = pd.DatetimeIndex(date).dayofyear.values
    g = 2 * np.pi / 365.25 * (doy - 1)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.deg2rad((hour_mid * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.deg2rad(lat)
    return np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha), doy


def _bucket_sim(h, params):
    """Water film on the leaf (mm), vectorised over stations; rows of h sorted by station, date, hour."""
    sid = h.station_id.values
    ts = pd.to_datetime(h.date_j).values.astype("datetime64[h]").astype(np.int64) + h.heure.values.astype(np.int64)
    stations = pd.unique(sid)
    t0, T, S = ts.min(), int(ts.max() - ts.min() + 1), len(stations)
    i_s, i_t = pd.Index(stations).get_indexer(sid), (ts - ts.min()).astype(int)
    rr, pm = np.zeros((S, T)), np.zeros((S, T))
    rr[i_s, i_t] = np.nan_to_num(h.rr.values)
    pm[i_s, i_t] = np.nan_to_num(h.pm_wet.values)
    out = np.zeros((len(h), len(params)), dtype=np.float32)
    for j, (wmax, a_rain, c_cond, k_evap) in enumerate(params):
        rain, cond, evap = rr * a_rain, np.clip(-pm, 0, None) * c_cond, np.clip(pm, 0, None) * k_evap
        W, Wt = np.zeros(S), np.zeros((S, T), dtype=np.float32)
        for k in range(T):
            W = np.minimum(wmax, np.maximum(0.0, W + rain[:, k] + cond[:, k] - evap[:, k]))
            Wt[:, k] = W
        out[:, j] = Wt[i_s, i_t]
    return out


REGIME_DATE = pd.Timestamp("2018-04-01")   # network-wide change of the leaf-wetness sensors


def regime(date_j):
    """1 after the spring-2018 sensor change (always 1 for the test years 2024 and 2026), else 0."""
    return (pd.to_datetime(pd.Series(np.asarray(date_j))) >= REGIME_DATE).astype("float32").values


def hourly_frame(folder, physics, context):
    """Hourly features of every station of `folder` (one row per row of the hourly files)."""
    h = _read(folder, "hourly").merge(_stations(folder), on="station_id", how="left")
    h = h.sort_values(["station_id", "date_j", "heure"]).reset_index(drop=True)
    date = pd.to_datetime(h.date_j)
    h["post"] = (date >= REGIME_DATE).astype("float32").values
    h["doy"] = date.dt.dayofyear.values
    h["hs"], h["hc"] = np.sin(2 * np.pi * h.heure / 24), np.cos(2 * np.pi * h.heure / 24)
    h["ds"], h["dc"] = np.sin(2 * np.pi * h.doy / 365.25), np.cos(2 * np.pi * h.doy / 365.25)
    h["rgw"] = h.rg.values * 10000 / 3600
    g = h.groupby("station_id", sort=False)
    if physics:
        t, u = h.t.values, h.u.values.clip(1, 100)
        es = _sat_vp(t); ea = es * u / 100
        h["vpd"] = es - ea
        td = 237.3 * np.log(ea / 0.6108) / (17.27 - np.log(ea / 0.6108))
        h["td"], h["dd"] = td, t - td
        h["dd5"], h["dt50"] = h.i5 - td, h.i5 - t
        se, _ = _solar(date.values, h.heure.values - 0.5, h.latitude.values, h.longitude.values)
        h["sin_elev"] = se
        ra_h = 1361 * (1 + 0.033 * np.cos(2 * np.pi * h.doy.values / 365.25)) * np.clip(se, 0, None)
        rso = (0.75 + 2e-5 * h.altitude.values) * ra_h
        h["kt"] = np.clip(np.where(se > 0.15, h.rgw.values / np.maximum(rso, 1.0), np.nan), 0, 1.3)
        h["kt_day"] = h.groupby(["station_id", "date_j"]).kt.transform("mean")
        h["kt_fill"] = h.groupby("station_id", sort=False).kt_day.transform(lambda s: s.ffill().bfill())
        kt_eff = np.clip(h.kt_fill.values, 0.3, 1.0)
        tk = t + 273.16
        h["rnl"] = 5.67e-8 * tk ** 4 * (0.34 - 0.14 * np.sqrt(np.clip(ea, 0.01, None))) * (1.35 * kt_eff - 0.35)
        h["rn"] = 0.77 * h.rgw.values - h.rnl.values
        ra = 208.0 / np.clip(h.vt.values / 3.6, 0.3, None)
        delta = 4098 * es / (t + 237.3) ** 2
        pres = 101.3 * np.exp(-h.altitude.values / 8434.0)
        gamma, rho_cp, lam = 0.665e-3 * pres, 1013.0 * 1.2 * pres / 101.3, 2.45e6
        h["pm_wet"] = (delta * h.rn.values + rho_cp * h.vpd.values / ra) / (delta + gamma) / lam * 3600   # mm/h
        h["pm_rad"] = delta * h.rn.values / (delta + gamma) / lam * 3600
        h["pm_aero"] = rho_cp * h.vpd.values / ra / (delta + gamma) / lam * 3600
    if context:
        g = h.groupby("station_id", sort=False)
        new = {}
        lag_cols = ["u", "vt"] + (["dd5", "dd", "pm_wet", "kt_fill"] if physics else [])
        for c in lag_cols:
            for k in (1, 2, 3):
                new[f"{c}_l{k}"] = g[c].shift(k)
            for k in (1, 2):
                new[f"{c}_f{k}"] = g[c].shift(-k)
        roll = [("u", [3, 6, 12]), ("vt", [6]), ("rgw", [6, 24]), ("t", [24])]
        if physics:
            roll.append(("dd5", [3, 6, 12]))
        for c, wins in roll:
            for w in wins:
                new[f"{c}_m{w}"] = g[c].transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
        rr = h.rr.fillna(0)
        gr = rr.groupby(h.station_id, sort=False)
        for w in (1, 3, 6, 12, 24, 72):
            new[f"rr_s{w}"] = gr.transform(lambda s, w=w: s.rolling(w, min_periods=1).sum())
        new["rr_f3"] = gr.transform(lambda s: s[::-1].rolling(3, min_periods=1).sum()[::-1])
        if physics:
            cond = pd.Series(np.clip(-h.pm_wet.fillna(0).values, 0, None), index=h.index)
            gc = cond.groupby(h.station_id, sort=False)
            for w in (6, 12):
                new[f"cond_s{w}"] = gc.transform(lambda s, w=w: s.rolling(w, min_periods=1).sum())
        last = pd.Series(np.where(rr.values > 0, np.arange(len(h)), np.nan)).groupby(h.station_id.values).ffill()
        new["h_since_rain"] = np.clip(np.arange(len(h)) - last.values, 0, 96)
        for c in ("u9", "u8"):
            new[f"{c}_s3"] = g[c].transform(lambda s: s.rolling(3, min_periods=1).sum())
        h = pd.concat([h, pd.DataFrame(new, index=h.index)], axis=1)
    if physics:
        W = _bucket_sim(h, BUCKETS)
        for j in range(W.shape[1]):
            h[f"W{j}"] = W[:, j]
    num = h.select_dtypes("number").columns
    h[num] = h[num].astype("float32")
    return h


# --------------------------------------------------------------------------------------- label cleaning
def clean_labels(h, d, min_dry_run=48, min_rain_hours=4, rain_mm=0.5, min_wet_run=24, min_sunny_hours=6,
                 max_day_gap=2.0, min_flag_hours=12):
    """Unreliable training labels -> NaN. h: hourly frame sorted by station, date, hour; d: daily frame.
    Returns cleaned copies of the label columns (h.h, d.dh) and a small report."""
    hh = h.h.astype("float64").where((h.h >= 0) & (h.h <= 1))
    key = (hh.ne(hh.shift()) | h.station_id.ne(h.station_id.shift())).cumsum()
    runs = pd.DataFrame({"k": key.values, "v": hh.values,
                         "rain": (h.rr.fillna(0).values >= rain_mm),
                         "sunny": ((h.u.values < 70) & (h.rg.values > 100))}).groupby("k").agg(
        v=("v", "first"), n=("v", "size"), rain=("rain", "sum"), sunny=("sunny", "sum"))
    bad = (((runs.v == 0) & (runs.n >= min_dry_run) & (runs.rain >= min_rain_hours))
           | ((runs.v == 1) & (runs.n >= min_wet_run) & (runs.sunny >= min_sunny_hours)))
    flag = key.map(bad).fillna(False).values.astype(bool)
    day = pd.DataFrame({"station_id": h.station_id.values, "date_j": h.date_j.values, "flag": flag,
                        "h": hh.values}).groupby(["station_id", "date_j"]).agg(
        nflag=("flag", "sum"), s=("h", "sum"), n=("h", "count")).reset_index()
    m = d[["station_id", "date_j", "dh"]].merge(day, on=["station_id", "date_j"], how="left")
    bad_day = ((m.nflag.fillna(0) >= min_flag_hours)
               | ((m.n == 24) & ((m.dh - m.s).abs() > max_day_gap))).values
    dh = d.dh.where(~bad_day)
    # hourly labels: flagged hours, plus every hour of a day whose daily label is unusable
    drop_days = set(zip(m.station_id.values[bad_day | m.dh.isna().values], m.date_j.values[bad_day | m.dh.isna().values]))
    in_drop = pd.Series(list(zip(h.station_id.values, h.date_j.values))).isin(drop_days).values
    hh = hh.where(~(flag | in_drop))
    report = dict(hours_removed=int(h.h.notna().sum() - hh.notna().sum()), hours_labelled=int(h.h.notna().sum()),
                  days_removed=int(d.dh.notna().sum() - dh.notna().sum()), days_labelled=int(d.dh.notna().sum()))
    return hh.values.astype("float32"), dh.values, report


# --------------------------------------------------------------- EM treatment of sensor faults (fault_em)
def run_faults(st, date, dh, pred, zrun=7):
    """Obvious faults: >= zrun days at 0 h while >= 1.5 h/day is expected; >= 5 days stuck at 24 h."""
    d = pd.DataFrame({"s": st, "date": date, "y": dh, "p": pred}).reset_index(drop=True)
    o = d.sort_values(["s", "date"])
    z = o.y <= 0.05
    rid = (z != z.groupby(o.s).shift()).cumsum()
    rl, rp = z.groupby(rid).transform("size"), o.p.groupby(rid).transform("sum")
    bad = z & (rl >= zrun) & (rp >= rl * 1.5)
    f = o.y >= 23.9
    rid = (f != f.groupby(o.s).shift()).cumsum()
    fl, fp = f.groupby(rid).transform("size"), o.p.groupby(rid).transform("mean")
    bad |= f & (fl >= 5) & (fp < 14)
    return bad.reindex(d.index).values.astype(bool)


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


# ------------------------------------------------------------------------------------------------ model
class Model:
    def __init__(self, physics_features=True, context_features=True, hourly_model=True, recalibration=True,
                 pinn_features=True, clean_labels=False, n_folds=5, hourly_sample=0.35, hourly_trees=400, pinn_epochs=24, seed=0,
                 fault_em=True, regime_flag=True, sensor_physics=True, pinn_lam_d=0.05):
        self.fault_em = fault_em
        self.sensor_physics, self.pinn_lam_d = sensor_physics, pinn_lam_d
        self.regime_flag = regime_flag
        self.physics_features = physics_features
        self.context_features = context_features
        self.hourly_model = hourly_model
        self.recalibration = recalibration
        self.pinn_features = pinn_features
        self.clean_labels = clean_labels
        self.clean_kw = {"month_ratio": (0.25, 4.0)}     # thresholds chosen on the 8-station holdout
        self.n_folds, self.hourly_sample, self.hourly_trees, self.seed = n_folds, hourly_sample, hourly_trees, seed
        self.pinn_epochs = pinn_epochs

    def _hf(self, folder, physics, context):
        h = hourly_frame(folder, physics, context)
        if not self.regime_flag:
            h = h.drop(columns=["post"])
        return h

    # -- PINN states -------------------------------------------------------------------------------
    def _pinn_frame(self, folder, is_test):
        return pinn_frame(folder, post_value=(1.0 if is_test else None) if self.regime_flag else 0.0)

    @staticmethod
    def _state_names(S):
        names = list(pinn_physics.STATE_NAMES)
        if S.shape[1] > len(names):
            names += list(pinn_physics.EXTRA_STATES)
        return names

    @staticmethod
    def _to_rows(hp, S, h, names):
        """PINN states (rows of the complete grid hp) -> rows of the hourly frame h, matched on station / day / hour."""
        key_p = pd.MultiIndex.from_arrays([hp.station_id.values, hp.date_j.values, hp.heure.values.astype(int)])
        key_h = pd.MultiIndex.from_arrays([h.station_id.values, h.date_j.values, h.heure.values.astype(int)])
        return pd.DataFrame(S, index=key_p, columns=names).reindex(key_h).set_index(h.index)

    def _pinn_fit_oof(self, train_dir, h, fold_of, nf, wday):
        """Trains one PINN (team_pinnEM_v4) per station fold; out-of-fold states of every hourly row (or None)."""
        hp = self._pinn_frame(train_dir, is_test=False)
        Xn, raw, y, valid, self.pinn_stats_ = pinn_physics.prepare(hp, coast=self.coast_)
        sid = hp.station_id.values
        hour = hp.heure.values.astype(int)
        fold = hp.station_id.map(fold_of).values
        w = None
        if self.fault_em:
            w = wday.reindex(pd.MultiIndex.from_arrays([hp.station_id, hp.date_j])).fillna(1.0).values.astype("float32")
        S = None
        models = []
        for k in range(nf):
            t0 = time.time()
            tr = fold != k
            m = pinn_physics.train(Xn[tr], raw[tr], y[tr], valid[tr], sid[tr], epochs=self.pinn_epochs,
                                   seed=self.seed + k, w=None if w is None else w[tr], hour=hour[tr],
                                   lam_d=self.pinn_lam_d, ice=self.sensor_physics)
            if m is None:
                return None
            va = np.where(fold == k)[0]
            Sk = pinn_physics.states(m, Xn[va], raw[va], sid[va])
            if S is None:
                S = np.zeros((len(hp), Sk.shape[1]), dtype=np.float32)
            S[va] = Sk
            models.append(m)
            print(f"PINN fold {k + 1}/{nf}: {time.time() - t0:.0f} s", flush=True)
        self.pinn_models_ = models
        self.pinn_names_ = self._state_names(S)
        return self._to_rows(hp, S, h, self.pinn_names_)

    def _pinn_states_test(self, test_dir, h):
        """States of the test rows, one frame per fold PINN."""
        hp = self._pinn_frame(test_dir, is_test=True)
        Xn, raw, _, _, _ = pinn_physics.prepare(hp, self.pinn_stats_, coast=self.coast_)
        sid = hp.station_id.values
        return [self._to_rows(hp, pinn_physics.states(m, Xn, raw, sid), h, self.pinn_names_) for m in self.pinn_models_]

    # -- daily model ------------------------------------------------------------------------------
    def _daily_X(self, d):
        X = d[DAILY_INPUTS].copy()
        if self.regime_flag:
            X["post"] = regime(d.date_j.values)
        doy = pd.to_datetime(d.date_j).dt.dayofyear
        X["ds"], X["dc"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        return X

    @staticmethod
    def _agg(h, p):
        a = pd.DataFrame({"station_id": h.station_id.values, "date_j": h.date_j.values, "p": p})
        a = a.groupby(["station_id", "date_j"]).p.agg(psum="sum", pn="count", pmax="max").reset_index()
        a["psum24"] = a.psum / a.pn.clip(lower=1) * 24
        a.loc[a.pn < 12, ["psum24", "pmax"]] = np.nan                    # too few hours: use the daily fallback
        return a[["station_id", "date_j", "psum24", "pmax"]]

    def _hparams(self):
        return dict(objective="cross_entropy", n_estimators=self.hourly_trees, learning_rate=0.08, num_leaves=127,
                    min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5,
                    verbose=-1, n_jobs=2, random_state=self.seed)

    def _daily_oof(self, d):
        """Leak-free daily reference: daily L1 LightGBM trained without the station (station folds)."""
        ok = d.dh.notna().values
        X, y = self._daily_X(d), d.dh.values
        st = np.array(sorted(d.station_id.unique()))
        rng = np.random.RandomState(self.seed)
        nf = int(max(2, min(5, len(st))))
        fo = {s: i % nf for i, s in enumerate(st[rng.permutation(len(st))])}
        f = d.station_id.map(fo).values
        oof = np.full(len(d), np.nan)
        for k in range(nf):
            tr, va = ok & (f != k), f == k
            if not va.any() or not tr.any():
                continue
            m = lgb.LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.05, num_leaves=31,
                                  min_child_samples=80, verbose=-1, n_jobs=2, random_state=self.seed)
            oof[va] = np.clip(m.fit(X[tr], y[tr]).predict(X[va]), 0, 24)
        return oof

    def _month_outliers(self, d, lo, hi):
        """Station-months whose measured wetness is far from a leak-free daily reference (station-fold OOF)."""
        ok = d.dh.notna().values
        X, y = self._daily_X(d), d.dh.values
        st = np.array(sorted(d.station_id.unique()))
        rng = np.random.RandomState(self.seed)
        nf = int(max(2, min(5, len(st))))
        fo = {s: i % nf for i, s in enumerate(st[rng.permutation(len(st))])}
        f = d.station_id.map(fo).values
        oof = np.full(len(d), np.nan)
        for k in range(nf):
            tr, va = ok & (f != k), f == k
            if not va.any() or not tr.any():
                continue
            m = lgb.LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.05, num_leaves=31,
                                  min_child_samples=80, verbose=-1, n_jobs=2, random_state=self.seed)
            oof[va] = np.clip(m.fit(X[tr], y[tr]).predict(X[va]), 0, 24)
        ym = d.station_id + "_" + d.date_j.str[:7]
        g = pd.DataFrame({"ym": ym, "o": d.dh, "p": np.where(ok, oof, np.nan)}).groupby("ym").mean()
        r = (g.o + 0.5) / (g.p + 0.5)
        bad_m = set(r.index[(r < lo) | (r > hi)])
        return ym.isin(bad_m).values & ok

    def fit(self, train_dir, external_dir=None):
        self.coast_ = pinn_physics.read_coast(external_dir) if (self.sensor_physics and self.pinn_features) else None
        d = read_daily(train_dir)
        h = None
        if self.clean_labels:
            h = self._hf(train_dir, self.physics_features, self.context_features)
            kw = dict(self.clean_kw)
            month_ratio = kw.pop("month_ratio", None)
            h["h"], d["dh"], self.clean_report_ = clean_labels(h, d, **kw)
            if month_ratio:
                bad = self._month_outliers(d, *month_ratio)
                d.loc[bad, "dh"] = np.nan
                drop = pd.MultiIndex.from_frame(d.loc[bad, ["station_id", "date_j"]])
                h.loc[pd.MultiIndex.from_arrays([h.station_id, h.date_j]).isin(drop), "h"] = np.nan
                self.clean_report_["month_outlier_days"] = int(bad.sum())
            print(f"clean_labels: {self.clean_report_}", flush=True)
        d = d[d.dh.notna()].reset_index(drop=True)
        d["w"] = 1.0
        if self.fault_em:
            ref = self._daily_oof(d)
            ref = np.where(np.isnan(ref), np.nanmedian(ref), ref)
            bad = run_faults(d.station_id.values, d.date_j.values, d.dh.values, ref)
            tau, (pi, mu, sd) = em_reliability(d.dh.values - ref)
            d["w"] = tau * (~bad)
            print(f"fault_em: run rules remove {bad.mean():.1%} days | EM pi={pi:.3f} mu={mu:.2f} sigma={sd:.2f} | "
                  f"{np.mean(tau < 0.5):.1%} days with weight < 0.5", flush=True)
            d = d[d.w > 0].reset_index(drop=True)
        y = d.dh.clip(0, 24).values
        self.daily_model_ = lgb.LGBMRegressor(objective="l1", n_estimators=500, learning_rate=0.04, num_leaves=31,
                                              min_child_samples=80, subsample=0.8, subsample_freq=1,
                                              colsample_bytree=0.8, verbose=-1, n_jobs=2, random_state=self.seed)
        self.daily_model_.fit(self._daily_X(d), y, sample_weight=d.w.values)
        if not self.hourly_model:
            return self
        if h is None:
            h = self._hf(train_dir, self.physics_features, self.context_features)
        stations = np.array(sorted(h.station_id.unique()))
        rng = np.random.RandomState(self.seed)
        nf = int(max(2, min(self.n_folds, len(stations))))
        fold_of = {s: i % nf for i, s in enumerate(stations[rng.permutation(len(stations))])}
        fold = h.station_id.map(fold_of).values
        # hourly weight = EM weight of its day (removed days -> 0; hours of days without dh keep weight 1)
        hw = np.ones(len(h), dtype=np.float32)
        if self.fault_em:
            dall = read_daily(train_dir)[["station_id", "date_j"]]
            wfull = dall.merge(d[["station_id", "date_j", "w"]], on=["station_id", "date_j"], how="left")
            dh_all = read_daily(train_dir).dh.notna().values
            wfull["w"] = np.where(dh_all, wfull.w.fillna(0.0), 1.0)     # labelled days missing from d were removed
            ws = pd.Series(wfull.w.values, index=pd.MultiIndex.from_frame(wfull[["station_id", "date_j"]]))
            self.wday_ = ws
            hw = ws.reindex(pd.MultiIndex.from_arrays([h.station_id, h.date_j])).fillna(1.0).values.astype("float32")
        self.hw_ = hw
        lab = h.h.notna().values & (hw > 0)
        self.pinn_models_ = []
        if self.pinn_features:
            P = self._pinn_fit_oof(train_dir, h, fold_of, nf, getattr(self, "wday_", None))
            if P is not None:
                h[list(P.columns)] = P.values            # in place: no copy of the hourly frame
        self.feat_ = [c for c in h.select_dtypes("number").columns if c != "h"]
        oof = np.full(len(h), np.nan, dtype=np.float32)
        self.hourly_models_ = []
        for k in range(nf):
            tr = np.where((fold != k) & lab)[0]
            tr = tr[rng.rand(len(tr)) < self.hourly_sample]
            m = lgb.LGBMRegressor(**self._hparams())
            m.fit(h.iloc[tr][self.feat_], h.h.values[tr].clip(0, 1), sample_weight=hw[tr])
            va = np.where(fold == k)[0]
            oof[va] = m.predict(h.iloc[va][self.feat_])
            self.hourly_models_.append(m)
        if self.recalibration:
            a = self._agg(h, oof)
            r = d.merge(a, on=["station_id", "date_j"], how="inner")
            r = r[r.psum24.notna()]
            self.recal_ = lgb.LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.04, num_leaves=15,
                                            min_child_samples=200, subsample=0.8, subsample_freq=1, verbose=-1,
                                            n_jobs=2, random_state=self.seed)
            r = r.assign(post=regime(r.date_j.values))
            self.recal_cols_ = ["psum24", "post"] if self.regime_flag else ["psum24"]
            self.recal_.fit(r[self.recal_cols_], r.dh.clip(0, 24).values, sample_weight=r.w.values)
        return self

    def predict(self, test_dir, external_dir=None):
        d = read_daily(test_dir)
        out = np.clip(self.daily_model_.predict(self._daily_X(d)), 0, 24)
        if self.hourly_model:
            h = self._hf(test_dir, self.physics_features, self.context_features)
            if getattr(self, "pinn_models_", []):
                X = h.reindex(columns=self.feat_)        # PINN columns are filled for each fold PINN in turn
                preds = []
                for P in self._pinn_states_test(test_dir, h):
                    X[list(P.columns)] = P.values
                    preds += [m.predict(X) for m in self.hourly_models_]
                p = np.mean(preds, axis=0)
            else:
                p = np.mean([m.predict(h[self.feat_]) for m in self.hourly_models_], axis=0)
            a = d[["station_id", "date_j"]].merge(self._agg(h, p), on=["station_id", "date_j"], how="left")
            ok = a.psum24.notna().values
            est = a.psum24.values
            if self.recalibration:
                a = a.assign(post=regime(a.date_j.values))
                est = np.where(ok, self.recal_.predict(a[self.recal_cols_].fillna(0)), np.nan)
            out = np.where(ok, np.clip(est, 0, 24), out)
        return pd.DataFrame({"station_id": d.station_id.values, "date": d.date_j.values, "dh": out})
