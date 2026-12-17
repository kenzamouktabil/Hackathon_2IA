"""Station-grouped cross-validation of the full Model (to compare configurations reliably).

Each fold holds out ~7 mainland stations (like a Kaggle score group) during the evaluation years and trains
on the other stations during the other years. Overseas stations always stay in training.

Usage:
    python cv_model.py --train <train_dir> --params '{"unet_epochs": 15}' --out cv_t4.csv
    python cv_model.py --train <train_dir> --config config_t4.json --folds 5 --only-folds 0,1
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Model  # noqa: E402


def make_split(src, dst, hold, years):
    for sub in ("train/daily", "train/hourly", "test/daily", "test/hourly"):
        os.makedirs(os.path.join(dst, sub), exist_ok=True)
    st = pd.read_csv(os.path.join(src, "stations.csv"), dtype={"station_id": str})
    st[~st.station_id.isin(hold)].to_csv(os.path.join(dst, "train/stations.csv"), index=False)
    st.to_csv(os.path.join(dst, "test/stations.csv"), index=False)
    truth = []
    for sid in st.station_id:
        for kind in ("daily", "hourly"):
            d = pd.read_csv(os.path.join(src, kind, f"{sid}.csv"), dtype={"station_id": str})
            ev = d.date_j.str[:4].isin(years)
            if sid in hold:
                t = d[ev].copy()
                if kind == "daily":
                    truth.append(t[["station_id", "date_j", "dh"]].rename(columns={"date_j": "date"}))
                t["dh" if kind == "daily" else "h"] = np.nan
                t.to_csv(os.path.join(dst, "test", kind, f"{sid}.csv"), index=False)
            else:
                d[~ev].to_csv(os.path.join(dst, "train", kind, f"{sid}.csv"), index=False)
    return pd.concat(truth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--external", help="folder of the external data (see external_data.md)")
    ap.add_argument("--config", help="JSON file of constructor parameters (merged with --params)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only-folds", default=None)
    ap.add_argument("--years", default="2022,2023,2025")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="cv_results.csv")
    a = ap.parse_args()
    params = json.load(open(a.config)) if a.config else {}
    params.update(json.loads(a.params))
    years = tuple(a.years.split(","))
    st = pd.read_csv(os.path.join(a.train, "stations.csv"), dtype={"station_id": str})
    metro = np.array(sorted(st[~st.station_id.str.startswith("97")].station_id))
    perm = np.random.RandomState(a.seed).permutation(metro)
    groups = [set(perm[k::a.folds]) for k in range(a.folds)]
    todo = range(a.folds) if a.only_folds is None else [int(x) for x in a.only_folds.split(",")]
    allres = []
    for k in todo:
        t0 = time.time()
        tmp = tempfile.mkdtemp(prefix=f"cvfold{k}_")
        try:
            truth = make_split(a.train, tmp, groups[k], years)
            model = Model(**params).fit(os.path.join(tmp, "train"), external_dir=a.external)
            model.unet_weight = 0.0
            pred = model.predict(os.path.join(tmp, "test"))
            model.unet_weight = 1.0
            pure = model.predict(os.path.join(tmp, "test"))
            pred = pred.merge(pure.rename(columns={"dh": "dh_unet"}), on=["station_id", "date"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        m = truth.dropna(subset=["dh"]).merge(pred, on=["station_id", "date"], suffixes=("", "_pred"))
        m["fold"] = k
        allres.append(m)
        e = m.dh - m.dh_pred
        print(f"fold {k}: MAE {e.abs().mean():.3f}  RMSE {np.sqrt((e ** 2).mean()):.3f}  "
              f"({len(m)} days, {time.time() - t0:.0f} s)", flush=True)
    r = pd.concat(allres)
    r.to_csv(a.out, index=False)
    e = r.dh - r.dh_pred
    per_station = e.abs().groupby(r.station_id).mean()
    print(f"\nparams: {params}")
    print(f"CV MAE {e.abs().mean():.3f} | RMSE {np.sqrt((e ** 2).mean()):.3f} | "
          f"mean of per-station MAE {per_station.mean():.3f} | per-fold MAE "
          f"{[round(x, 3) for x in e.abs().groupby(r.fold).mean()]}")


if __name__ == "__main__":
    main()
