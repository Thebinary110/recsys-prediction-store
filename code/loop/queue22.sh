#!/bin/bash
# finish #37 (drop 30 fold 28, drop 60 gap + 28), then #38 weights (clip 3, 10) on gap + 28
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue22.log
D0=feature5,feature18,feature24,feature23,$(cat loop/novec_drop.txt); P15='{"max_depth": 8, "min_child_weight": 200.0, "subsample": 0.9, "colsample_bytree": 0.4, "colsample_bynode": 1.0, "reg_lambda": 20.0, "reg_alpha": 2.0, "gamma": 0.0, "max_bin": 256}'
fe(){ if [ $1 = g ]; then echo "X2=x2g VALDAY=2026-10-28 SKIPDAY=2026-10-27"; else echo "X2=x2 VALDAY=2026-10-28"; fi; }
one(){ N=$1; F=$2; shift 2; [ -f runs/$N/val_pred.npy ] || { rm -rf runs/$N; loop/capped.sh 40 env PARAMS="$P15" $(fe $F) SEED=0 "$@" nice .venv/bin/python work/train_xgb.py $N > runs/q22.stdout 2>&1 || { echo "FAIL $N" >> $O; tail -2 runs/q22.stdout >> $O; return; }; }
  echo "RESULT $N: $(tail -1 runs/$N/log.txt | grep -o 'VAL AUC.*') | novec s0 $(tail -1 runs/L_novec_s0_$F/log.txt | grep -o 'VAL AUC.*')" >> $O; }
for KF in "30 28" "60 g" "60 28"; do set -- $KF; EX=$(.venv/bin/python -c "import json;print(','.join(json.load(open('loop/advdrop_rank.json'))[:$1]))"); one L_adv$1_s0_$2 $2 DROP="$D0,$EX"; done
echo "37_DONE" >> $O
loop/capped.sh 45 nice .venv/bin/python loop/advweight.py 2>&1 | grep -v -i "warn\|potential\|use a data\|set the device\|only be shown\|return func\|^$" >> $O
for C in 3 10; do for F in g 28; do one L_advw${C}_s0_$F $F DROP="$D0" WEIGHTS=work/cache/advw_c$C.npy; done; done
echo QUEUE22_DONE >> $O
