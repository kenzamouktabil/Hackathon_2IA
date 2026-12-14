# Code kit — hackathon 2026, leaf wetness

## What you hand in

A folder containing:

- `model.py`, defining a class `Model` (start from `team_template/model.py`):
  - `Model(**params)`: each original contribution is a boolean constructor parameter, `True` by default, so that it can be disabled for the ablation study;
  - `fit(train_dir, external_dir=None)`: all the preprocessing and the training; returns `self`;
  - `predict(test_dir, external_dir=None)`: returns a DataFrame with columns `station_id`, `date`, `dh`, one row per station and day of `test_dir/daily`, `dh` in hours (0 to 24).
- `requirements.txt`, with the exact version of every package.
- Any other module your code needs.
- If you use external data, `external_data.md` (see below). Do not hand in the data files themselves.

## External data

External data must be public and must not contain leaf wetness measurements, from any network. No data measured at the test stations, whatever the variable and the year, and no data from the test years, whatever their source, may be used for training or tuning. For each source, `external_data.md` gives:

- the name of the source and the exact URL of each downloaded file;
- its exact version (version number, or date of download if the source has none);
- where each file is placed in `external_dir` (relative path).

The organisers download these files themselves and place them in `external_dir` as declared. Your code reads the raw files from there, as downloaded, and does all the processing in `fit` and `predict` (this counts in the 6-hour training budget). **Each external source must be controlled by a boolean constructor parameter**, like an original contribution, so that it can be disabled for the ablation study. **The code must still work when a source does not cover some days of the test years.**

`fit` never sees the test data. Anything learned (normalisation, imputation, ...) must be learned in `fit`.

## Data format

`train_dir` and `test_dir` contain `stations.csv` (id, name, altitude, longitude, latitude), `daily/<station_id>.csv` and `hourly/<station_id>.csv`, with the columns of the INRAE repository. In `test_dir`, leaf wetness (`dh`, `h`) is empty.

`sample/` is a small dataset in this format, built from training stations only: 4 stations for training (2022) and 2 others playing the role of test stations (2023).

## Check before handing in

In a fresh environment:

```bash
python -m venv env && env/bin/pip install -r my_team/requirements.txt
# or with conda: conda create -p ./env python=3.12 && env/bin/python -m pip install -r my_team/requirements.txt
env/bin/python run.py --team my_team --train sample/train --test sample/test
# with external data, laid out as declared in external_data.md:
env/bin/python run.py --team my_team --train sample/train --test sample/test --external my_external_dir
env/bin/python run.py --team my_team --train sample/train --test sample/test --params '{"my_contribution": false}'
```

After the hackathon, the organisers will use the same `run.py` to re-run your code on the full data, once as is and once per contribution disabled.
