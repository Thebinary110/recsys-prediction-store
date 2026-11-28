#!/bin/bash
cd $HOME/Desktop/kca-data_eng/sharechat
while pgrep -f loop/prep_oof.py >/dev/null; do sleep 30; done
grep -q "^done" loop/out_prep_oof.log || { echo "PREP FAILED" >> loop/out/queue6.txt; exit 1; }
NV=$(cat loop/novec_drop.txt)
BASEHARD=novec XS=oof FOLDX=1 DROP=$NV loop/exp.sh oof hard
BASEHARD=novec TRAIN=loop/train_cat.py DROP=$NV loop/exp.sh catid add CATCOLS=feature18,feature23,feature5,feature20,feature12,feature9
echo QUEUE6_DONE >> loop/out/queue6.txt
