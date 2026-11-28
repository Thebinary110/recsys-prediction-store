#!/bin/bash
# non-eligible #5 xfs: ExcelFormer seed 1 (bag with seed 0 = xf_27 / xf1), lean column load, 45 GB cap
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue18.log
mkdir -p runs; ln -sfn xf_27 runs/XR_xfs_s0_27; ln -sfn xf1 runs/XR_xfs_s0_28
for F in 27 28; do N=XR_xfs_s1_$F; [ -f runs/$N/val_pred.npy ] && continue; VD=""; [ $F = 27 ] && VD="VALDAY=2026-10-27"
  loop/capped.sh 45 env $VD SEED=1 BS=1024 nice .venv/bin/python work/train_excelformer.py $N >> runs/xfs.stdout 2>&1 || { echo "FAIL $N" >> $O; tail -3 runs/xfs.stdout >> $O; exit 1; }
  echo "$(date '+%F %T') $N $(tail -1 runs/$N/log.txt)" >> $O; done
BASE8=x8 nice .venv/bin/python loop/xr/xeval.py xfs xf 2>&1 | grep -v Warn >> $O; echo QUEUE18_DONE >> $O
