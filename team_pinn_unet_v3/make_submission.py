"""Convert run.py output (station_id,date,dh) into the Kaggle format (id,dh) of sample_submission.csv."""
import sys
import pandas as pd

pred_path, sample_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
p = pd.read_csv(pred_path, dtype={"station_id": str})
p["id"] = p.station_id + "_" + p.date
s = pd.read_csv(sample_path)[["id"]]
sub = s.merge(p[["id", "dh"]], on="id", how="left")
assert sub.dh.notna().all(), f"{sub.dh.isna().sum()} ids without prediction"
sub.to_csv(out_path, index=False)
print(f"{len(sub)} rows written to {out_path}")
