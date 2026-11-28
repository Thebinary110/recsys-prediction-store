#!/bin/bash
# Round 6 #26: distilled TabM screen (seed 0; folds 27, 28, gap). Never submits.
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue11.log; S=${SEEDS:-0}
for s in $S; do
 for F in 27 28 g; do
  N=L_dtabm_s${s}_$F; [ -f runs/$N/val_pred.npy ] && continue
  if [ $F = g ]; then FE="X2=x2g VALDAY=2026-10-28 SKIPDAY=2026-10-27"; else FE="VALDAY=2026-10-$F"; fi
  env $FE SOFT=0.75 TEACHER=work/cache/teacher_fc.npy FIXEP=1 SEED=$s .venv/bin/python work/train_tabm.py $N > /dev/null 2> runs_err_dtabm.txt || { echo "FAIL $N"; tail -5 runs_err_dtabm.txt >> $O; }
  echo "$(date '+%F %T') $N $(grep -o 'VAL AUC.*' runs/$N/log.txt | tail -1)" >> $O
 done
done
echo "QUEUE11_DONE $S" >> $O
