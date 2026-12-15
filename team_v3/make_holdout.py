"""Build a local replica of the competition split from the training data (for validation / ablation).

Holdout stations (unseen) x holdout years: their inputs go to <out>/test (dh emptied), the truth to
<out>/truth.csv. Training = the other stations, other years. Usage:
    python make_holdout.py <train_dir> <out_dir> [seed]
"""
import os
import sys

import numpy as np
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
YEARS = ("2023", "2025")
st = pd.read_csv(os.path.join(src, "stations.csv"), dtype={"station_id": str})
metro = st[~st.station_id.str.startswith("97")].station_id.values
hold = set(np.random.RandomState(seed).choice(metro, 8, replace=False))
for sub in ("train/daily", "train/hourly", "test/daily", "test/hourly"):
    os.makedirs(os.path.join(out, sub), exist_ok=True)
st[~st.station_id.isin(hold)].to_csv(os.path.join(out, "train/stations.csv"), index=False)
st.to_csv(os.path.join(out, "test/stations.csv"), index=False)
truth = []
for sid in st.station_id:
    for kind in ("daily", "hourly"):
        d = pd.read_csv(os.path.join(src, kind, f"{sid}.csv"), dtype={"station_id": str})
        is_test_year = d.date_j.str[:4].isin(YEARS)
        if sid not in hold:
            d[~is_test_year].to_csv(os.path.join(out, "train", kind, f"{sid}.csv"), index=False)
        t = d[is_test_year].copy()
        if kind == "daily" and sid in hold:
            truth.append(t[["station_id", "date_j", "dh"]].rename(columns={"date_j": "date"}))
        if sid in hold:
            t["dh" if kind == "daily" else "h"] = np.nan
            t.to_csv(os.path.join(out, "test", kind, f"{sid}.csv"), index=False)
pd.concat(truth).to_csv(os.path.join(out, "truth.csv"), index=False)
print("holdout stations:", sorted(hold))
