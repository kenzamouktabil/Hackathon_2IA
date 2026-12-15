#!/usr/bin/env bash
# Full pipeline on the T4 container. Usage: bash team/run_t4.sh <data_dir>   (data_dir contains train/, test/, sample_submission.csv)
set -euo pipefail
DATA=${1:-hackathon-2-ia-2026}
KIT=$DATA/code_kit
TEAM=$(dirname "$0")
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, lightgbm; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| lightgbm', lightgbm.__version__)"

echo "== 1. smoke test on the kit sample (fast parameters)"
python $KIT/run.py --team $TEAM --train $KIT/sample/train --test $KIT/sample/test --out /tmp/sample_preds.csv \
       --params '{"unet_epochs": 1, "unet_seeds": 1, "n_seeds": 1, "daily_rounds": 50}'

echo "== 2. final training (default parameters = final configuration) and prediction"
mkdir -p outputs
python $KIT/run.py --team $TEAM --train $DATA/train --test $DATA/test --out outputs/preds.csv 2>&1 | tee outputs/train.log
python $TEAM/make_submission.py outputs/preds.csv $DATA/sample_submission.csv outputs/submission.csv
echo "Kaggle file: outputs/submission.csv"
