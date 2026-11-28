#!/bin/bash
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue25.log
loop/capped.sh 40 nice loop/xr/xfold.sh x8 "3 4 5" >> $O 2>&1 || { echo FAIL_X8 >> $O; }
for S in 0 1 2; do for F in 27 28; do ln -sfn XR_x8_s${S}_$F runs/XR_x8a_s${S}_$F; done; done
echo "== x8six: xr8 slot 6 seeds vs 3 seeds" >> $O; BASE8=x8a nice .venv/bin/python loop/xr/xeval.py x8 xr8 2>&1 | grep -v Warn >> $O; echo X8SIX_DONE >> $O
N=XR_xfs_s1_27; rm -rf runs/$N
env VALDAY=2026-10-27 SEED=1 BS=512 LR=0.0005 nice .venv/bin/python work/train_excelformer.py $N >> runs/xfs.stdout 2>&1 || { echo "FAIL $N" >> $O; tail -2 runs/xfs.stdout | cut -c1-300 >> $O; exit 1; }
echo "$(date '+%F %T') $N $(tail -1 runs/$N/log.txt) | seed 0: $(tail -1 runs/xf_27/log.txt)" >> $O; echo QUEUE25_DONE >> $O
