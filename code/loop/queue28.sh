#!/bin/bash
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue28.log
loop/capped.sh 60 nice .venv/bin/python analysis/transforms.py >> $O 2>&1 || { echo FAIL_BUILD >> $O; exit 1; }
for V in x2 x2yj x2bc x2log x2sq; do for F in 28 27; do N=L_tf${V}_s0_$F; [ -f runs/$N/val_pred.npy ] && continue; rm -rf runs/$N
  loop/capped.sh 30 env X2=$V VALDAY=2026-10-$F SOFT=0.75 TEACHER=work/cache/teacher_fc.npy FIXEP=1 SEED=0 NOTEN=1 nice .venv/bin/python work/train_tabm.py $N > runs/tf.stdout 2>&1 || { echo "FAIL $N" >> $O; tail -2 runs/tf.stdout | cut -c1-200 >> $O; continue; }
  echo "RESULT $V fold $F: $(tail -1 runs/$N/log.txt | grep -o 'VAL AUC [0-9.]*') | earlier quantile-normal run $(tail -1 runs/L_dtabm_s0_$F/log.txt | grep -o 'VAL AUC [0-9.]*')" >> $O; done; done
echo QUEUE28_DONE >> $O
