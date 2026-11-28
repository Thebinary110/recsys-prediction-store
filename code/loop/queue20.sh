#!/bin/bash
# non-eligible #9 agx: AutoGluon stack on the 256 top cross-row columns, folds 27 / 28, then scored as an added member
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue20.log
for F in x27 x28; do [ -f runs/L_ag_s0_$F/val_pred.npy ] && continue
  loop/capped.sh 20 nice .venv/bin/python work/ag_prep_xr.py $F >> $O 2>&1 || { echo "FAIL prep $F" >> $O; exit 1; }
  AGMEM=35 AGRATIO=1.5 loop/capped.sh 40 nice ~/venvs/ag/bin/python work/ag_fold.py $F 5400 > runs/ag_$F.stdout 2>&1 || { echo "FAIL ag $F" >> $O; tail -3 runs/ag_$F.stdout >> $O; exit 1; }
  echo "$(date '+%F %T') $F $(grep -o 'VAL AUC.*' runs/L_ag_s0_$F/log.txt | tail -1)" >> $O; done
ln -sfn L_ag_s0_x27 runs/XR_agx_s0_27; ln -sfn L_ag_s0_x28 runs/XR_agx_s0_28
nice .venv/bin/python loop/xr/xadd.py agx 2>&1 | grep -v Warn >> $O; echo QUEUE20_DONE >> $O
