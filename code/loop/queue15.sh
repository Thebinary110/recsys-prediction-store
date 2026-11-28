#!/bin/bash
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue15.log
for F in 28 g 27; do
  [ -f runs/L_ag_s0_$F/val_pred.npy ] && continue
  [ -f work/cache/ag_${F}_va.feather ] || loop/capped.sh 45 nice .venv/bin/python work/ag_prep.py $F >> $O 2>&1 || { echo "PREP FAIL $F" >> $O; continue; }
  loop/capped.sh 45 nice ~/venvs/ag/bin/python work/ag_fold.py $F 7200 > runs/ag_$F.stdout 2>&1 || echo "FAIL $F" >> $O
  echo "$(date '+%F %T') $F $(grep -o 'VAL AUC.*' runs/L_ag_s0_$F/log.txt | tail -1)" >> $O
done
echo QUEUE15_DONE >> $O
