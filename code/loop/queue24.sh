#!/bin/bash
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue24.log
for NORM in 0 1; do for F in 28 g 27; do N=L_rkg${NORM}_s0_$F; [ -f runs/$N/val_pred.npy ] && continue; rm -rf runs/$N
  loop/capped.sh 40 env FOLD=$F NORM=$NORM PAIRS=1 nice .venv/bin/python loop/rank_global.py $N > runs/rkg.stdout 2>&1 || { echo "FAIL $N" >> $O; tail -3 runs/rkg.stdout >> $O; continue; }
  echo "RESULT $N norm=$NORM: $(grep -o 'round [0-9]* val AUC [0-9.]*' runs/$N/log.txt | awk '{printf "%s:%s ", $2, $5}') | novec s0 $(tail -1 runs/L_novec_s0_$F/log.txt | grep -o 'VAL AUC [0-9.]*')" >> $O; done; done
echo QUEUE24_DONE >> $O
