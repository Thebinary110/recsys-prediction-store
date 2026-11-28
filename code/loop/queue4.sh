#!/bin/bash
# remaining experiments, measured against the accepted novec variant (BASEHARD=novec), features on top of novec drop list
while kill -0 1694690 2>/dev/null; do sleep 20; done
export BASEHARD=novec; NV=$(cat loop/novec_drop.txt)
loop/exp.sh top300 hard DROP=$(cat loop/top300_drop.txt)
for x in pca pvdev hada rowst; do XS=$x loop/exp.sh $x hard DROP=$NV; done
P='{"max_depth": 0, "min_child_weight": 200.0, "subsample": 0.9, "colsample_bytree": 0.4, "colsample_bynode": 1.0, "reg_lambda": 20.0, "reg_alpha": 2.0, "gamma": 0.0, "max_bin": 256, "grow_policy": "lossguide", "max_leaves": 255}'
loop/exp.sh lossg2 hard DROP=$NV PARAMS="$P"
TRAIN=loop/train_cat.py loop/exp.sh cat add DROP=$NV
echo Q4DONE
