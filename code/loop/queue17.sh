#!/bin/bash
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue17.log
for T in tw dtw; do for F in 27 28 g; do
  N=L_${T}_s0_$F; [ -f runs/$N/val_pred.npy ] && continue
  if [ $F = g ]; then FE="X2=x2g VALDAY=2026-10-28 SKIPDAY=2026-10-27"; else FE="VALDAY=2026-10-$F"; fi
  DT=""; [ $T = dtw ] && DT="SOFT=0.75 TEACHER=work/cache/teacher_fc.npy"
  loop/capped.sh 40 env $FE $DT SEED=0 nice .venv/bin/python work/train_tower.py $N > runs_err_tw.txt 2>&1 || { echo "FAIL $N"; tail -3 runs_err_tw.txt; } >> $O
  echo "$(date '+%F %T') $N $(grep -o 'VAL AUC.*' runs/$N/log.txt | tail -1)" >> $O
done; done
echo QUEUE17_DONE >> $O
