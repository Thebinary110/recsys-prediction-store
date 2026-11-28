#!/bin/bash
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue14.log; D=$(cat loop/novec_drop.txt)
TRAIN=work/train_hgb.py loop/fold.sh hgb "1 2" hard DROP="$D" >> $O 2>&1 && echo HGB12_DONE >> $O
until grep -q QUEUE13_DONE loop/out_queue13.log; do sleep 30; done
for t in hgb hgb2; do echo "=== POOL +$t" >> $O; SWAP=hx=$t EXTRA=hx nice .venv/bin/python loop/wopt2.py pool 2>&1 | grep -v Warn >> $O; done
echo QUEUE14_DONE >> $O
