#!/bin/bash
until grep -q Q2DONE loop/out_queue2.log 2>/dev/null; do sleep 30; done
P='{"max_depth": 0, "min_child_weight": 200.0, "subsample": 0.9, "colsample_bytree": 0.4, "colsample_bynode": 1.0, "reg_lambda": 20.0, "reg_alpha": 2.0, "gamma": 0.0, "max_bin": 256, "grow_policy": "lossguide", "max_leaves": 255}'
loop/exp.sh lossg2 hard PARAMS="$P"
echo Q3DONE
