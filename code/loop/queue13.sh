#!/bin/bash
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue13.log; D=$(cat loop/novec_drop.txt)
until grep -q QUEUE12_DONE loop/out_queue12.log; do sleep 30; done
TRAIN=work/train_hgb.py loop/fold.sh hgb2 "0" hard DROP="$D" ES=0 ITERS=1200 >> $O 2>&1 && echo HGB2_DONE >> $O
echo QUEUE13_DONE >> $O
