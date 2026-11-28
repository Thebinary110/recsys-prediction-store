#!/bin/bash
# Round 6 #27/#28: HistGradientBoosting screen. Never submits.
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue12.log; D=$(cat loop/novec_drop.txt)
TRAIN=work/train_hgb.py loop/fold.sh hgb "0" hard DROP="$D" >> $O 2>&1 && echo HGB_DONE >> $O
TRAIN=work/train_hgb.py loop/fold.sh dhgb "0" dist DROP="$D" TEACHER=work/cache/teacher_fc.npy >> $O 2>&1 && echo DHGB_DONE >> $O
echo QUEUE12_DONE >> $O
