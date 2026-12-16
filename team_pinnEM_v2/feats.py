"""Feature engineering for leaf-wetness duration (daily dh) from INRAE AgroClim station data."""
import glob
import os

import numpy as np
import pandas as pd

DAILY_VARS = ["tm", "tn", "tx", "um", "un", "ux", "u8", "u9", "u4", "rr", "rrx", "rg", "par", "v", "vx",
              "etpp", "i1n", "i1x", "i5m", "i5n", "i5x", "s1n", "s1x", "s5m", "itn", "itx", "iun", "iux"]
HOURLY_VARS = ["t", "u", "rr", "rg", "vt", "vx", "i5", "par_h"]


def read_stations(folder):
    st = pd.read_csv(os.path.join(folder, "stations.csv"), dtype={"station_id": str})
    return st[["station_id", "altitude", "longitude", "latitude"]]


def read_daily(folder):
    files = sorted(glob.glob(os.path.join(folder, "daily", "*.csv")))
    d = pd.concat([pd.read_csv(f, dtype={"station_id": str}) for f in files], ignore_index=True)
    d["date"] = pd.to_datetime(d.date_j)
    return d


def read_hourly(folder):
    files = sorted(glob.glob(os.path.join(folder, "hourly", "*.csv")))
    out = []
    for f in files:
        h = pd.read_csv(f, dtype={"station_id": str})
        out.append(h)
    h = pd.concat(out, ignore_index=True)
    h["date"] = pd.to_datetime(h.date_j)
    return h


def dewpoint(t, rh):
    rh = np.clip(rh, 1, 100)
    g = np.log(rh / 100.0) + 17.62 * t / (243.12 + t)
    return 243.12 * g / (17.62 - g)


def svp(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def clean_hourly(h):
    """Basic physical-range filtering of the raw (unfiltered) hourly data."""
    h = h.copy()
    h.loc[(h.t < -40) | (h.t > 50), "t"] = np.nan
    h.loc[(h.u < 1) | (h.u > 100), "u"] = np.nan
    h.loc[(h.rr < 0) | (h.rr > 100), "rr"] = np.nan
    h.loc[(h.rg < 0) | (h.rg > 450), "rg"] = np.nan
    h.loc[(h.vt < 0) | (h.vt > 80), "vt"] = np.nan
    h.loc[(h.i5 < -45) | (h.i5 > 60), "i5"] = np.nan
    return h


def hourly_grid(h):
    """Reindex each station onto a complete hourly grid, add timestamp and lag/lead features."""
    h = clean_hourly(h)
    h["ts"] = h["date"] + pd.to_timedelta(h["heure"], unit="h")
    parts = []
    for sid, g in h.groupby("station_id", sort=False):
        g = g.drop_duplicates("ts").set_index("ts").sort_index()
        full = pd.date_range(g.index.min(), g.index.max(), freq="h")
        g = g.reindex(full)
        g["station_id"] = sid
        g.index.name = "ts"
        parts.append(g.reset_index())
    h = pd.concat(parts, ignore_index=True)
    # restore the "day" convention: heure 1..24 belongs to date_j (hour 24 = midnight of next day)
    h["date"] = (h.ts - pd.Timedelta(hours=1)).dt.floor("D")
    h["heure"] = ((h.ts - h.date) / pd.Timedelta(hours=1)).astype(int)
    h["td"] = dewpoint(h.t, h.u)
    h["dpd"] = h.t - h.td
    h["vpd"] = svp(h.t) * (1 - np.clip(h.u, 0, 100) / 100)
    h["dt_i5"] = h.i5 - h.t  # canopy-level (50 cm) minus 2 m temperature -> radiative cooling
    h["dpd_i5"] = h.i5 - h.td  # dew point depression at the 50 cm level (where the sensor is)
    h["wet_rain"] = (h.rr > 0).astype(float)
    g = h.groupby("station_id", sort=False)
    for k in [1, 2, 3, 6]:
        h[f"rr_cum{k}"] = g.rr.transform(lambda s: s.rolling(k, min_periods=1).sum())
    h["rr_cum12"] = g.rr.transform(lambda s: s.rolling(12, min_periods=1).sum())
    h["rr_cum24"] = g.rr.transform(lambda s: s.rolling(24, min_periods=1).sum())
    # hours since last rain (capped)
    def since(s):
        rain = (s > 0).values
        out = np.empty(len(s)); c = 99.0
        for i, r in enumerate(rain):
            c = 0.0 if r else min(c + 1, 99.0)
            out[i] = c
        return pd.Series(out, index=s.index)
    h["h_since_rain"] = g.rr.transform(since)
    for v in ["u", "dpd", "rg", "vt", "t", "dpd_i5", "dt_i5"]:
        for k in [1, 2, 3]:
            h[f"{v}_lag{k}"] = g[v].shift(k)
        for k in [1, 2]:
            h[f"{v}_lead{k}"] = g[v].shift(-k)
    h["u_max6"] = g.u.transform(lambda s: s.rolling(6, min_periods=1).max())
    h["u_min6"] = g.u.transform(lambda s: s.rolling(6, min_periods=1).min())
    h["rg_cum6"] = g.rg.transform(lambda s: s.rolling(6, min_periods=1).sum())
    h["du"] = h.u - h.u_lag1
    h["dt"] = h.t - h.t_lag1
    # hours since RH dropped below 85 % (persistence of dew)
    def since_dry(s):
        dry = (s < 85).values
        out = np.empty(len(s)); c = 0.0
        for i, d in enumerate(dry):
            c = 0.0 if d else min(c + 1, 99.0)
            out[i] = c
        return pd.Series(out, index=s.index)
    h["h_humid_run"] = g.u.transform(since_dry)
    h["hod_sin"] = np.sin(2 * np.pi * h.heure / 24)
    h["hod_cos"] = np.cos(2 * np.pi * h.heure / 24)
    h["night"] = (h.rg.fillna(0) <= 1).astype(float)
    return h


HOURLY_MODEL_FEATS = None  # filled below


def hourly_model_features(hg, stations, doy=True):
    cols = ["t", "u", "rr", "rg", "vt", "vx", "i5", "td", "dpd", "vpd", "dt_i5", "dpd_i5",
            "rr_cum1", "rr_cum2", "rr_cum3", "rr_cum6", "rr_cum12", "rr_cum24", "h_since_rain",
            "u_max6", "u_min6", "rg_cum6", "du", "dt", "h_humid_run", "hod_sin", "hod_cos", "heure"]
    cols += [c for c in hg.columns if "_lag" in c or "_lead" in c]
    F = hg[cols].astype("float32")
    st = stations.set_index("station_id")
    for c in ["altitude", "latitude", "longitude"]:
        F[c] = hg.station_id.map(st[c]).astype("float32").values
    if doy:
        d = hg.date.dt.dayofyear.values
        F["doy_sin"] = np.sin(2 * np.pi * d / 365.25).astype("float32")
        F["doy_cos"] = np.cos(2 * np.pi * d / 365.25).astype("float32")
    return F


def hourly_daily_aggregates(hg):
    """Daily aggregates of the hourly series (physically motivated counts)."""
    h = hg
    a = pd.DataFrame({"station_id": h.station_id, "date": h.date})
    for thr in [80, 85, 87, 90, 92, 94, 96, 98]:
        a[f"n_u{thr}"] = (h.u >= thr).astype(float).where(h.u.notna())
    for thr in [1, 2, 3, 4]:
        a[f"n_dpd{thr}"] = (h.dpd <= thr).astype(float).where(h.dpd.notna())
        a[f"n_dpdi5_{thr}"] = (h.dpd_i5 <= thr).astype(float).where(h.dpd_i5.notna())
    a["n_rain"] = (h.rr > 0).astype(float).where(h.rr.notna())
    a["n_night_u90"] = ((h.u >= 90) & (h.night > 0)).astype(float).where(h.u.notna())
    a["n_day_u90"] = ((h.u >= 90) & (h.night == 0)).astype(float).where(h.u.notna())
    a["n_calm_humid"] = ((h.u >= 87) & (h.vt <= 7)).astype(float).where(h.u.notna())
    # Gleason-like CART rule proxy: DPD<3.7 and wind < 2.5 m/s (vt in km/h? keep generic)
    a["n_cart"] = ((h.dpd < 3.7) & (h.vt < 9)).astype(float).where(h.dpd.notna())
    a["n_valid"] = h.u.notna().astype(float)
    a["dpd_min"] = h.dpd
    a["dpd_mean"] = h.dpd
    a["dpdi5_min"] = h.dpd_i5
    a["u_h_mean"] = h.u
    a["vt_night"] = h.vt.where(h.night > 0)
    a["u_morning"] = h.u.where(h.heure.between(5, 9))
    a["u_evening"] = h.u.where(h.heure.between(19, 24))
    a["u_noon"] = h.u.where(h.heure.between(12, 15))
    a["dti5_night"] = h.dt_i5.where(h.night > 0)
    agg = {c: "sum" for c in a.columns if c.startswith("n_")}
    agg.update({"dpd_min": "min", "dpd_mean": "mean", "dpdi5_min": "min", "u_h_mean": "mean",
                "vt_night": "mean", "u_morning": "mean", "u_evening": "mean", "u_noon": "mean",
                "dti5_night": "mean"})
    return a.groupby(["station_id", "date"]).agg(agg).reset_index()


def daily_features(d, stations, hagg=None, doy=True):
    X = d[["station_id", "date"]].copy()
    for v in DAILY_VARS:
        X[v] = d[v] if v in d else np.nan
    X["dtr"] = d.tx - d.tn
    X["td_min"] = dewpoint(d.tn, d.ux)
    X["td_mean"] = dewpoint(d.tm, d.um)
    X["dpd_mean_d"] = d.tm - X.td_mean
    X["vpd_d"] = svp(d.tm) * (1 - d.um / 100)
    X["u4_u9"] = d.u9 - d.u4 if "u4" in d else np.nan
    X = X.merge(stations, on="station_id", how="left")
    if hagg is not None:
        X = X.merge(hagg, on=["station_id", "date"], how="left")
    # previous / next day context (wetness at midnight boundary)
    X = X.sort_values(["station_id", "date"])
    g = X.groupby("station_id", sort=False)
    ctx = ["rr", "u9", "um", "ux", "un"] + (["n_u90", "n_dpd2", "u_evening", "u_morning"] if hagg is not None else [])
    for v in ctx:
        X[f"{v}_prev"] = g[v].shift(1)
        X[f"{v}_next"] = g[v].shift(-1)
    X["rr_3d"] = g.rr.transform(lambda s: s.rolling(3, min_periods=1).sum())
    X["rr_7d"] = g.rr.transform(lambda s: s.rolling(7, min_periods=1).sum())
    X["um_7d"] = g.um.transform(lambda s: s.rolling(7, min_periods=1).mean())
    if doy:
        dd = X.date.dt.dayofyear
        X["doy_sin"] = np.sin(2 * np.pi * dd / 365.25)
        X["doy_cos"] = np.cos(2 * np.pi * dd / 365.25)
    return X
