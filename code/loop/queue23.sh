#!/bin/bash
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue23.log
D=feature5,feature18,feature24,feature23,$(cat loop/novec_drop.txt); P15='{"max_depth": 8, "min_child_weight": 200.0, "subsample": 0.9, "colsample_bytree": 0.4, "colsample_bynode": 1.0, "reg_lambda": 20.0, "reg_alpha": 2.0, "gamma": 0.0, "max_bin": 256}'
for F in 27 28 g; do
  [ -f work/cache/train_x2pe2$F.feather ] || loop/capped.sh 40 nice .venv/bin/python loop/privest2.py $F 2>&1 | grep -E "^20|Error|assert" >> $O
  [ -f work/cache/train_x2pe2$F.feather ] || { echo "FAIL privest2 $F" >> $O; exit 1; }
  if [ $F = g ]; then FE="VALDAY=2026-10-28 SKIPDAY=2026-10-27"; else FE="VALDAY=2026-10-$F"; fi
  for S in 0 1 2; do N=L_pe2_s${S}_$F; [ -f runs/$N/val_pred.npy ] && continue
    loop/capped.sh 40 env DROP="$D" PARAMS="$P15" X2=x2pe2$F $FE SEED=$S nice .venv/bin/python work/train_xgb.py $N > runs/pe2.stdout 2>&1 || { echo "FAIL $N" >> $O; tail -2 runs/pe2.stdout >> $O; exit 1; }
    echo "RESULT $N $(tail -1 runs/$N/log.txt | grep -o 'VAL AUC.*') | novec s$S $(tail -1 runs/L_novec_s${S}_$F/log.txt | grep -o 'VAL AUC.*')" >> $O; done; done
nice .venv/bin/python loop/pe_eval.py 2>&1 | grep -v -i warn >> $O; echo QUEUE23_DONE >> $O
