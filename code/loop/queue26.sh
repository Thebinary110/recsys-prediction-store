#!/bin/bash
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue26.log; F4="grep -v -i -E warn|potential|use a data|set the device|only be shown|return func|^$"
grep -q reconstruction $O 2>/dev/null || loop/capped.sh 45 nice .venv/bin/python loop/tdecomp.py 2>&1 | grep -E "^20" >> $O
grep -q "reconstruction" $O || { echo FAIL_TDECOMP >> $O; exit 1; }
for F in 28 g 27; do TF=$([ $F = g ] && echo gap || echo $F)
  [ -f work/cache/teacher_proj_$TF.npy ] || loop/capped.sh 45 nice .venv/bin/python loop/tproj.py $F 2>&1 | grep -E "^20" >> $O
  [ -f work/cache/teacher_proj_$TF.npy ] || { echo "FAIL tproj $F" >> $O; exit 1; }
  if [ $F = g ]; then FE="X2=x2g VALDAY=2026-10-28 SKIPDAY=2026-10-27"; else FE="X2=x2 VALDAY=2026-10-$F"; fi
  for S in 0 1 2; do N=L_tp_s${S}_$F; [ -f runs/$N/val_pred.npy ] && continue; rm -rf runs/$N
    loop/capped.sh 40 env DROP=feature5,feature18,feature24,feature23 $FE SEED=$S SOFT=0.75 TEACHER=work/cache/teacher_proj_$TF.npy nice .venv/bin/python work/train_xgb.py $N > runs/tp.stdout 2>&1 || { echo "FAIL $N" >> $O; tail -2 runs/tp.stdout >> $O; exit 1; }
    echo "RESULT $N $(tail -1 runs/$N/log.txt | grep -o 'VAL AUC.*')" >> $O; done; done
TAG=tp SLOT=dx3 nice .venv/bin/python loop/pe_eval.py 2>&1 | grep -v -i warn >> $O; echo QUEUE26_DONE >> $O
