#!/bin/bash
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue21.log
loop/capped.sh 35 nice .venv/bin/python loop/advdrop.py >> $O 2>&1 || { echo FAIL_RANK >> $O; exit 1; }
D0=feature5,feature18,feature24,feature23,$(cat loop/novec_drop.txt); P15='{"max_depth": 8, "min_child_weight": 200.0, "subsample": 0.9, "colsample_bytree": 0.4, "colsample_bynode": 1.0, "reg_lambda": 20.0, "reg_alpha": 2.0, "gamma": 0.0, "max_bin": 256}'
for K in 15 30 60; do EX=$(.venv/bin/python -c "import json;print(','.join(json.load(open('loop/advdrop_rank.json'))[:$K]))")
  for F in g 28; do if [ $F = g ]; then FE="X2=x2g VALDAY=2026-10-28 SKIPDAY=2026-10-27"; else FE="X2=x2 VALDAY=2026-10-28"; fi
    loop/capped.sh 40 env DROP="$D0,$EX" PARAMS="$P15" $FE SEED=0 nice .venv/bin/python work/train_xgb.py L_adv${K}_s0_$F > runs/adv.stdout 2>&1 || { echo "FAIL $K $F" >> $O; continue; }
    echo "RESULT drop $K fold $F: $(tail -1 runs/L_adv${K}_s0_$F/log.txt | grep -o 'VAL AUC.*') | novec s0 $(tail -1 runs/L_novec_s0_$F/log.txt | grep -o 'VAL AUC.*')" >> $O; done; done
echo QUEUE21_DONE >> $O
