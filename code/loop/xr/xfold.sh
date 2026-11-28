#!/bin/bash
# usage: loop/xr/xfold.sh <tag> "<seeds>" [env assignments...]; runs XR_<tag>_s<S>_{27,28}. Defaults: X2=x10xr (xr8 features), xgb3 params.
set -e
TAG=$1; SEEDS=$2; shift 2; DROP0=feature5,feature18,feature24,feature23
for S in $SEEDS; do for F in 27 28; do
  N=runs/XR_${TAG}_s${S}_$F; [ -f $N/val_pred.npy ] && continue
  env DROP=${DROP:-$DROP0} X2=${X2:-x10xr} VALDAY=2026-10-$F SEED=$S "$@" .venv/bin/python ${TRAIN:-work/train_xgb.py} XR_${TAG}_s${S}_$F > /dev/null 2>runs_err_xr_$TAG.txt || { echo "FAIL $N"; tail -5 runs_err_xr_$TAG.txt; exit 1; }
  echo "$(date '+%F %T') $N $(grep -o 'VAL AUC.*' $N/log.txt | tail -1)"
done; done; rm -f runs_err_xr_$TAG.txt
