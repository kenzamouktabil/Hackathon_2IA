"""Template of the class each team hands in. Replace the content, keep the interface.

Interface
---------
    Model(**params)         every original contribution is a boolean constructor parameter,
                            True by default, so that it can be disabled for the ablation study
    fit(train_dir, external_dir=None)
                            does all the preprocessing and trains the model; returns self
    predict(test_dir, external_dir=None)
                            returns a DataFrame with columns ['station_id', 'date', 'dh'],
                            one row per station and day of test_dir/daily, dh in hours (0 to 24)

train_dir and test_dir have the distributed format (CSV files: stations.csv, daily/, hourly/).
fit never sees the test data. Anything learned (normalisation, imputation, ...) is learned in fit.
External data are read from external_dir, laid out exactly as declared in external_data.md
(raw files as downloaded, not a preprocessed extract). The organisers download them again themselves.
Each external source must be controlled by a boolean constructor parameter, so that it can be
disabled for the ablation study, and the code must work when a source does not cover some days
of the test years.

This example is a simple baseline with one "contribution" (calendar variables) to show the mechanism.
"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DAILY_INPUTS = ["tm", "tn", "tx", "um", "un", "ux", "u8", "u9", "rr", "rg", "v", "vx"]


def read_daily(folder):
    files = sorted(glob.glob(os.path.join(folder, "daily", "*.csv")))
    d = pd.concat([pd.read_csv(f, dtype={"station_id": str}) for f in files], ignore_index=True)
    st = pd.read_csv(os.path.join(folder, "stations.csv"), dtype={"station_id": str})
    return d.merge(st[["station_id", "altitude", "longitude", "latitude"]], on="station_id", how="left")


class Model:
    def __init__(self, calendar_features=True):
        self.calendar_features = calendar_features  # contribution 1: day-of-year variables

    def _features(self, d):
        X = d[DAILY_INPUTS + ["altitude", "longitude", "latitude"]].copy()
        if self.calendar_features:
            doy = pd.to_datetime(d.date_j).dt.dayofyear
            X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        return X

    def fit(self, train_dir, external_dir=None):
        d = read_daily(train_dir)
        d = d[d.dh.notna()]
        self.model_ = HistGradientBoostingRegressor(loss="absolute_error", random_state=0)
        self.model_.fit(self._features(d), d.dh)
        return self

    def predict(self, test_dir, external_dir=None):
        d = read_daily(test_dir)
        dh = np.clip(self.model_.predict(self._features(d)), 0, 24)
        return pd.DataFrame({"station_id": d.station_id, "date": d.date_j, "dh": dh})
