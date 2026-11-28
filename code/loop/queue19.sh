#!/bin/bash
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue19.log
D=feature5,feature18,feature24,feature23,$(cat loop/novec_drop.txt); P15='{"max_depth": 8, "min_child_weight": 200.0, "subsample": 0.9, "colsample_bytree": 0.4, "colsample_bynode": 1.0, "reg_lambda": 20.0, "reg_alpha": 2.0, "gamma": 0.0, "max_bin": 256}'
for F in 27 28; do
  [ -f work/cache/train_x2pe$F.feather ] || loop/capped.sh 40 nice .venv/bin/python loop/privest.py $F >> $O 2>&1 || { echo "FAIL privest $F" >> $O; exit 1; }
  loop/capped.sh 40 env DROP="$D" PARAMS="$P15" X2=x2pe$F VALDAY=2026-10-$F SEED=0 nice .venv/bin/python work/train_xgb.py L_pe_s0_$F > runs/pe_$F.stdout 2>&1 || { echo "FAIL xgb $F" >> $O; tail -3 runs/pe_$F.stdout >> $O; exit 1; }
  echo "RESULT fold $F: pe $(tail -1 runs/L_pe_s0_$F/log.txt | grep -o 'VAL AUC.*') | novec s0 $(tail -1 runs/L_novec_s0_$F/log.txt | grep -o 'VAL AUC.*')" >> $O
done; echo QUEUE19_DONE >> $O
