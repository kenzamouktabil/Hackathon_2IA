"""Hourly input frame of the PINN (columns of pinn_physics.IN_COLS and of pinn_physics.prepare).

Same physics as the team's original pinn_inputs_et_appels.py, with three additions:
  - physical-range filtering of the raw hourly data (the hourly files are not filtered by INRAE);
  - each station is put on a COMPLETE hourly grid (missing hours become NaN rows), so that the recursions of the
    PINN (water film, sorption) never jump over a gap;
  - regime indicator `post` (network-wide change of the wetness sensors in spring 2018).
"""
import glob
import os

import numpy as np
import pandas as pd

REGIME_DATE = pd.Timestamp("2018-04-01")


def read_stations(folder):
    return pd.read_csv(os.path.join(folder, "stations.csv"), dtype={"station_id": str})[
        ["station_id", "altitude", "longitude", "latitude"]]


def read_daily(folder):
    files = sorted(glob.glob(os.path.join(folder, "daily", "*.csv")))
    d = pd.concat([pd.read_csv(f, dtype={"station_id": str}) for f in files], ignore_index=True)
    return d


def _read_hourly(folder):
    files = sorted(glob.glob(os.path.join(folder, "hourly", "*.csv")))
    return pd.concat([pd.read_csv(f, dtype={"station_id": str}) for f in files], ignore_index=True)


def _clean(h):
    for c, lo, hi in [("t", -40, 50), ("u", 1, 100), ("rr", 0, 100), ("rg", 0, 450), ("vt", 0, 80),
                      ("i5", -45, 60), ("vx", 0, 60)]:
        if c in h:
            h.loc[(h[c] < lo) | (h[c] > hi), c] = np.nan
    return h


def _grid(h):
    h["ts"] = pd.to_datetime(h.date_j) + pd.to_timedelta(h.heure, unit="h")
    parts = []
    for sid, g in h.groupby("station_id", sort=True):
        g = g.drop_duplicates("ts").set_index("ts").sort_index()
        g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="h"))
        g["station_id"] = sid
        g.index.name = "ts"
        parts.append(g.reset_index())
    h = pd.concat(parts, ignore_index=True)
    date = (h.ts - pd.Timedelta(hours=1)).dt.floor("D")       # hour 24 belongs to date_j
    h["date_j"] = date.dt.strftime("%Y-%m-%d")
    h["heure"] = ((h.ts - date) / pd.Timedelta(hours=1)).astype(int)
    return h


def _sat_vp(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def _solar(date, hour_mid, lat, lon):
    doy = pd.DatetimeIndex(date).dayofyear.values
    g = 2 * np.pi / 365.25 * (doy - 1)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.deg2rad((hour_mid * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.deg2rad(lat)
    return np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha), doy


def pinn_frame(folder, post_value=None):
    """One row per hour, sorted by station then time, on a complete hourly grid.
    post_value: None -> regime computed from the date (training); 1.0 -> current regime (test years)."""
    h = _grid(_clean(_read_hourly(folder)))
    h = h.merge(read_stations(folder), on="station_id", how="left")
    h = h.sort_values(["station_id", "ts"]).reset_index(drop=True)
    date = pd.to_datetime(h.date_j)

    h["post"] = (date >= REGIME_DATE).astype("float32").values if post_value is None else float(post_value)
    h["doy"] = date.dt.dayofyear.values
    h["hs"], h["hc"] = np.sin(2 * np.pi * h.heure / 24), np.cos(2 * np.pi * h.heure / 24)
    h["ds"], h["dc"] = np.sin(2 * np.pi * h.doy / 365.25), np.cos(2 * np.pi * h.doy / 365.25)
    h["rgw"] = h.rg.values * 10000 / 3600

    t, u = h.t.values, h.u.values.clip(1, 100)
    es = _sat_vp(t)
    ea = es * u / 100
    h["vpd"] = es - ea
    lea = np.log(ea / 0.6108)
    td = 237.3 * lea / (17.27 - lea)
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
    h["pm_wet"] = (delta * h.rn.values + rho_cp * h.vpd.values / ra) / (delta + gamma) / lam * 3600

    num = h.select_dtypes("number").columns
    h[num] = h[num].astype("float32")
    if "h" not in h:
        h["h"] = np.nan
    return h
