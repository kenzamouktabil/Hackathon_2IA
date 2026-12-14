#!/usr/bin/env bash
# Validation croisée locale avec le run.py du prof.
# Usage : bash scripts/cv.sh [params_json]   ex. bash scripts/cv.sh '{"calendar_features": false}'
set -e
PARAMS=${1:-"{}"}
NF=5
mkdir -p results
: > results/cv_scores.txt
for f in $(seq 0 $((NF-1))); do
  [ -d data/cv_fold$f ] || python scripts/make_split.py --src data/train --out data/cv_fold$f --fold $f --nfolds $NF
  python code_kit/run.py --team team --train data/cv_fold$f/train --test data/cv_fold$f/test \
      --truth data/cv_fold$f/truth.csv --params "$PARAMS" --out results/pred_fold$f.csv \
      | grep "Score" | tee -a results/cv_scores.txt
done
python - "$PARAMS" <<'PY'
import re, sys
v = [float(re.findall(r'([\d.]+) h', l)[0]) for l in open('results/cv_scores.txt')]
print(f"MAE CV moyenne ({len(v)} folds) : {sum(v)/len(v):.3f} h  | params = {sys.argv[1]}")
PY
