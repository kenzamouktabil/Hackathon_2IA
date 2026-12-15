"""Physics-based leaf wetness: hourly Penman-Monteith water balance on the wetness sensor.

Wet-surface latent heat flux (Monteith & Unsworth 1990; Sentelhas et al. 2006):
    LE = [Δ·Rn + ρ·cp·VPD / ra] / (Δ + γ)    (W m-2, >0 evaporation, <0 condensation / dew)
    ra = 307·sqrt(D / U)  (leaf boundary layer, D = 0.07 m)
Net radiation of the sensor: shortwave from rg, longwave loss from FAO-56 with a cloudiness factor
estimated from the clearness of the day (carried over to the night). Rain is intercepted up to the storage
capacity. The surface is wet while its stored water > 0.
"""
import numpy as np
import pandas as pd

SIGMA = 5.67e-8
LV = 2.45e6


def extraterrestrial_hourly(lat_deg, doy, hour):
    """Clear-sky (Rso ≈ 0.75 Ra) hourly radiation, W m-2, solar time ≈ UTC + lon/15 ignored (local hour)."""
    lat = np.deg2rad(lat_deg)
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    w = np.pi / 12 * ((hour - 0.5) - 12)  # mid-hour solar angle (hour = end of interval)
    cosz = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(w)
    return 0.75 * 1367 * dr * np.clip(cosz, 0, None)


def simulate(hg, stations, rn_scale=1.0, wmax=0.3, rain_frac=1.0, dew_eff=1.0, D=0.07):
    """hg: hourly grid (station_id, ts, date, heure, t, u, rr, rg, vt). Returns daily wet-hours per station-day."""
    lat = hg.station_id.map(stations.set_index("station_id").latitude).values
    out = []
    for sid, g in hg.groupby("station_id", sort=False):
        idx = g.index.values
        T = g.t.interpolate(limit=3).fillna(10).values
        RH = np.clip(g.u.interpolate(limit=3).fillna(80).values, 1, 100)
        rr = g.rr.fillna(0).values
        rs = g.rg.fillna(0).values * 10000 / 3600  # J cm-2 h-1 -> W m-2
        U = np.maximum(g.vt.fillna(5).values / 3.6, 0.3)  # km/h -> m/s
        doy = g.ts.dt.dayofyear.values
        hr = g.heure.values
        rso = extraterrestrial_hourly(lat[idx[0]], doy, hr)
        # cloudiness: daytime ratio rs/rso, smoothed, carried over to the night
        ratio = np.where(rso > 50, np.clip(rs / np.maximum(rso, 1), 0.25, 1.0), np.nan)
        kt = pd.Series(ratio).ffill().fillna(0.6).rolling(3, min_periods=1).mean().values
        es = 0.6108 * np.exp(17.27 * T / (T + 237.3))
        ea = es * RH / 100
        vpd = es - ea
        delta = 4098 * es / (T + 237.3) ** 2 * 1000  # Pa/K
        gamma = 66.0  # Pa/K
        rho_cp = 1.2 * 1013
        Tk = T + 273.15
        rnl = SIGMA * Tk ** 4 * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0.01))) * (1.35 * kt - 0.35)
        rn = rn_scale * ((1 - 0.23) * rs - rnl)
        ra = 307 * np.sqrt(D / U)
        le = (delta * rn + rho_cp * vpd * 1000 / ra) / (delta + gamma)  # W m-2
        e_mm = le * 3600 / LV  # mm per hour (>0 evaporation)
        W = 0.0
        wet = np.empty(len(T), dtype=np.float32)
        for i in range(len(T)):
            gain = rain_frac * rr[i] + (dew_eff * -e_mm[i] if e_mm[i] < 0 else 0.0)
            loss = e_mm[i] if e_mm[i] > 0 else 0.0
            if gain > 0:
                W = min(wmax, W + gain)
                wet[i] = 1.0
            else:
                # fraction of the hour during which the surface stays wet while evaporating
                if W > 0:
                    frac = min(1.0, W / loss) if loss > 0 else 1.0
                    W = max(0.0, W - loss)
                    wet[i] = frac
                else:
                    wet[i] = 0.0
        out.append(pd.DataFrame({"station_id": sid, "date": g.date.values, "pm": wet}))
    o = pd.concat(out)
    return o.groupby(["station_id", "date"]).pm.sum().reset_index()
