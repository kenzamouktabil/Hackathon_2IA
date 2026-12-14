"""Run a team's model: fit on the training folder, predict on the test folder, check the output.

This is the script the organisers will use after the hackathon to re-run every team's code.
Teams should run it on the sample data before handing in their code.

Usage
-----
    python run.py --team <team folder> --train <train folder> --test <test folder>
                  [--external <external data folder>] [--params '{"contribution_name": false}']
                  [--truth truth.csv] [--out predictions.csv]

    --team    folder containing model.py, which defines the class Model
    --external folder containing the external data declared in external_data.md, laid out as declared
               (passed to fit and predict as external_dir; None if not given)
    --params  constructor parameters as JSON, e.g. to disable a contribution for the ablation
    --truth   used by the organisers only: file of true values; if given, the score is computed
              (MAE over all the days of the test stations and years)

Run it with the Python of the team's environment.
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd


def load_model_class(team_dir):
    sys.path.insert(0, os.path.abspath(team_dir))  # lets model.py import the team's other modules
    spec = importlib.util.spec_from_file_location("team_model", os.path.join(team_dir, "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Model


def expected_rows(test_dir):
    """All (station, day) pairs of the test folder: the predictions must cover them all."""
    rows = []
    for f in sorted(os.listdir(os.path.join(test_dir, "daily"))):
        d = pd.read_csv(os.path.join(test_dir, "daily", f), usecols=["station_id", "date_j"],
                        dtype={"station_id": str})
        rows.append(d.rename(columns={"date_j": "date"}))
    return pd.concat(rows, ignore_index=True)


def check(pred, test_dir):
    if not isinstance(pred, pd.DataFrame) or list(pred.columns) != ["station_id", "date", "dh"]:
        raise ValueError("predict must return a DataFrame with columns ['station_id', 'date', 'dh']")
    pred = pred.assign(station_id=pred.station_id.astype(str),
                       date=pd.to_datetime(pred.date).dt.strftime("%Y-%m-%d"))
    if pred.duplicated(["station_id", "date"]).any():
        raise ValueError("predict returned several predictions for the same station and day")
    exp = expected_rows(test_dir)
    m = exp.merge(pred, on=["station_id", "date"], how="left")
    if m.dh.isna().any():
        raise ValueError(f"{m.dh.isna().sum()} station-days of the test folder have no prediction, "
                         f"e.g. {m[m.dh.isna()].head(3).values.tolist()}")
    if not np.isfinite(m.dh).all() or (m.dh < 0).any() or (m.dh > 24).any():
        raise ValueError("predictions must be finite and between 0 and 24 hours")
    return m


def score(pred, truth_path):
    t = pd.read_csv(truth_path, dtype={"station_id": str}).dropna(subset=["dh"])
    m = t.merge(pred, on=["station_id", "date"], suffixes=("_true", "_pred"))
    m["year"] = m.date.str[:4]
    err = (m.dh_true - m.dh_pred).abs()
    return err.mean(), err.groupby([m.station_id, m.year]).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--external")
    ap.add_argument("--params", default="{}")
    ap.add_argument("--truth")
    ap.add_argument("--out", default="predictions.csv")
    a = ap.parse_args()

    Model = load_model_class(a.team)
    model = Model(**json.loads(a.params))
    t0 = time.time()
    model.fit(a.train, external_dir=a.external)
    t1 = time.time()
    pred = check(model.predict(a.test, external_dir=a.external), a.test)
    t2 = time.time()
    pred.to_csv(a.out, index=False)
    print(f"fit : {t1 - t0:.0f} s ; predict : {t2 - t1:.0f} s ; {len(pred)} predictions written to {a.out}")
    if a.truth:
        s, per = score(pred, a.truth)
        print(per.rename("MAE").to_string())
        print(f"Score (MAE over all test days) : {s:.3f} h")


if __name__ == "__main__":
    main()
