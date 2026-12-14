"""Build a local validation split that mimics the official test, in the same folder format,
so that the teacher's run.py can be used with --truth.

  train : non-held-out stations, all years except the validation years
  test  : held-out stations, validation years only, with dh and h emptied
  truth.csv : station_id, date, dh of the test part

Usage:
  python scripts/make_split.py --src data/train --out data/cv_fold0 --fold 0 --nfolds 5 --years 2023 2025
"""
import argparse, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--nfolds", type=int, default=5)
ap.add_argument("--years", nargs="+", default=["2023", "2025"])
ap.add_argument("--keep_overseas_in_test", action="store_true",
                help="by default overseas stations (97...) are never held out, as in the official test")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

st = pd.read_csv(os.path.join(a.src, "stations.csv"), dtype={"station_id": str})
cand = st.station_id if a.keep_overseas_in_test else st.station_id[~st.station_id.str.startswith("97")]
cand = np.array(sorted(cand))
np.random.default_rng(a.seed).shuffle(cand)
held = set(np.array_split(cand, a.nfolds)[a.fold])
years = set(a.years)

for part in ["train", "test"]:
    for sub in ["daily", "hourly"]:
        os.makedirs(os.path.join(a.out, part, sub), exist_ok=True)

truth = []
for sid in st.station_id:
    for sub, tcol in [("daily", "dh"), ("hourly", "h")]:
        df = pd.read_csv(os.path.join(a.src, sub, f"{sid}.csv"), dtype={"station_id": str})
        in_years = df.date_j.str[:4].isin(years)
        if sid in held:
            te = df[in_years].copy()
            if sub == "daily":
                truth.append(te[["station_id", "date_j", "dh"]].rename(columns={"date_j": "date"}))
            te[tcol] = np.nan
            te.to_csv(os.path.join(a.out, "test", sub, f"{sid}.csv"), index=False)
        else:
            df[~in_years].to_csv(os.path.join(a.out, "train", sub, f"{sid}.csv"), index=False)

st[~st.station_id.isin(held)].to_csv(os.path.join(a.out, "train", "stations.csv"), index=False)
st[st.station_id.isin(held)].to_csv(os.path.join(a.out, "test", "stations.csv"), index=False)
pd.concat(truth).to_csv(os.path.join(a.out, "truth.csv"), index=False)
print(f"fold {a.fold}: {len(held)} held-out stations -> {sorted(map(str, held))}")
