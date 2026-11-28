#!/bin/bash
# usage: loop/fold.sh <tag> "<seeds>" <slot hard|dist|add> [extra env assignments...]
# env XS=<suffix>: feature set x2<XS> (folds 27/28) and x2<XS>g (gap). TRAIN=<script> (default work/train_xgb.py)
# Default params = tune15 (hard and dist slots both use the tune15 config unless PARAMS is passed).
set -e
TAG=$1; SEEDS=$2; SLOT=$3; shift 3
P15='{"max_depth": 8, "min_child_weight": 200.0, "subsample": 0.9, "colsample_bytree": 0.4, "colsample_bynode": 1.0, "reg_lambda": 20.0, "reg_alpha": 2.0, "gamma": 0.0, "max_bin": 256}'
TRAIN=${TRAIN:-work/train_xgb.py}; DROP0=feature5,feature18,feature24,feature23
for S in $SEEDS; do
  for F in 27 28 g; do
    N=runs/L_${TAG}_s${S}_$F; [ -f $N/val_pred.npy ] && continue
    if [ $F = g ]; then FE="X2=x2${XS}g VALDAY=2026-10-28 SKIPDAY=2026-10-27"; TE=work/cache/teacher_fc_gap.npy
    else FE="X2=x2${XS} VALDAY=2026-10-$F"; TE=work/cache/teacher_fc_$F.npy; fi
    [ -n "$FOLDX" ] && FE="${FE/X2=x2${XS}g/X2=x2${XS}g}" && FE="$(echo "$FE" | sed -E "s/X2=[^ ]+/X2=x2${XS}$F/")"   # per-fold feature files x2<XS>{27,28,g}
    DT=""; [[ $SLOT = dist || $SLOT = dx5 ]] && DT="SOFT=0.75 TEACHER=$TE"
    env DROP=${DROP:-$DROP0} PARAMS="${PARAMS:-$P15}" $FE $DT SEED=$S "$@" .venv/bin/python $TRAIN L_${TAG}_s${S}_$F > /dev/null 2>runs_err_$TAG.txt || { echo "FAIL $N"; tail -5 runs_err_$TAG.txt; exit 1; }
    echo "$(date '+%F %T') $N $(tail -1 $N/log.txt | grep -o 'VAL AUC.*')"
  done
done
rm -f runs_err_$TAG.txt
