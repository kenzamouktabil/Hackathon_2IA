"""Naive baseline (reference for the report, not the submitted model).

3 one-dimensional U-Nets on the RAW hourly measurements only (temperature, humidity, rain, radiation, wind, 50 cm
temperature, rain accumulations, time since rain, humid-run length + altitude, latitude, time of day / season,
2018 regime indicator). No physics (no PINN, no derived physical variable, no external data) and no treatment of the
sensor faults (all labelled days are used with the same weight). Prediction = mean of the 3 U-Nets.
"""
import gc
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feats import hourly_grid, read_hourly, read_stations  # noqa: E402
from unet import RAW_CH, build_arrays, predict_unet, train_unet  # noqa: E402


def _log(*a):
    print("[baseline]", *a, flush=True)


class Model:
    def __init__(self, unet_epochs=15, unet_seeds=3, unet_base=48, unet_bs=512, seed=0):
        self.unet_epochs, self.unet_seeds, self.unet_base = unet_epochs, unet_seeds, unet_base
        self.unet_bs, self.seed = unet_bs, seed

    def _arrays(self, folder, is_test):
        hg = hourly_grid(read_hourly(folder))
        out = build_arrays(hg[["station_id", "ts", "date", "heure", "h"] + RAW_CH], read_stations(folder),
                           post_value=1.0 if is_test else None, ch=RAW_CH)
        del hg
        gc.collect()
        return out

    def fit(self, train_dir, external_dir=None):
        t0 = time.time()
        A, di, uh = self._arrays(train_dir, is_test=False)
        d = pd.concat([pd.read_csv(os.path.join(train_dir, "daily", f), dtype={"station_id": str})
                       for f in sorted(os.listdir(os.path.join(train_dir, "daily"))) if f.endswith(".csv")])
        d = d[d.dh.notna()]
        lab = pd.MultiIndex.from_arrays([di.station_id.values, di.date.dt.strftime("%Y-%m-%d").values]).isin(
            pd.MultiIndex.from_arrays([d.station_id.values, d.date_j.values]))
        self.unets_ = []
        for k in range(self.unet_seeds):
            t1 = time.time()
            self.unets_.append(train_unet(A, di, uh, lab, epochs=self.unet_epochs, bs=self.unet_bs,
                                          base=self.unet_base, seed=self.seed + 7 + k, nc=len(RAW_CH)))
            _log(f"U-Net {k + 1}/{self.unet_seeds}: {time.time() - t1:.0f} s")
        _log(f"fit done in {time.time() - t0:.0f} s")
        return self

    def predict(self, test_dir, external_dir=None):
        A, di, _ = self._arrays(test_dir, is_test=True)
        up = np.mean([predict_unet(m, nm, A, di) for m, nm in self.unets_], axis=0)
        u = pd.DataFrame({"station_id": di.station_id.values, "date": di.date.dt.strftime("%Y-%m-%d").values, "u": up})
        files = sorted(f for f in os.listdir(os.path.join(test_dir, "daily")) if f.endswith(".csv"))
        d = pd.concat([pd.read_csv(os.path.join(test_dir, "daily", f), dtype={"station_id": str}) for f in files])
        out = d[["station_id", "date_j"]].rename(columns={"date_j": "date"}).merge(u, on=["station_id", "date"], how="left")
        out["dh"] = np.clip(out.u.fillna(out.u.median()), 0, 24)
        return out[["station_id", "date", "dh"]]
