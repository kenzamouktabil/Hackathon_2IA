"""Weights of the average physics branch (PINN -> MLP) / U-Net, from the csv written by cv_model.py (no retraining).
usage: python cv_weights.py results/cv_pinn_mlp_unet.csv"""
import sys
import pandas as pd

r = pd.read_csv(sys.argv[1])
r = r[r.physics.notna() & r.unet.notna()]
print(f"{len(r)} days, groups {sorted(r.fold.unique())}")
for w in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]:
    p = ((1 - w) * r.physics + w * r.unet).clip(0, 24)
    e = (r.dh - p).abs()
    print(f"U-Net weight {w:.1f} : MAE {e.mean():.3f}  per group {[round(x, 3) for x in e.groupby(r.fold).mean()]}")
