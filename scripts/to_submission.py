"""Convert the predictions.csv written by run.py into the Kaggle submission format,
keeping only the ids of sample_submission.csv.

Usage: python scripts/to_submission.py --pred predictions.csv --sample data/sample_submission.csv --out submission.csv
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True)
ap.add_argument("--sample", required=True)
ap.add_argument("--out", default="submission.csv")
a = ap.parse_args()

p = pd.read_csv(a.pred, dtype={"station_id": str})
p["id"] = p.station_id + "_" + p.date
s = pd.read_csv(a.sample)[["id"]].merge(p[["id", "dh"]], on="id", how="left")
assert s.dh.notna().all(), f"{s.dh.isna().sum()} ids without prediction"
s.to_csv(a.out, index=False)
print(f"{len(s)} rows written to {a.out}")
