#!/bin/bash
# candT19 = candT with the tune15 slot replaced by tune19 (seeds 0-2): full refits, same procedure as build_candT.sh
for S in 0 1 2; do env X2=x2 DROP=feature5,feature18,feature24,feature23 SEED=$S PARAMS='{"max_depth": 6, "min_child_weight": 100.0, "subsample": 0.6, "colsample_bytree": 0.5, "colsample_bynode": 0.5, "reg_lambda": 5.0, "reg_alpha": 8.0, "gamma": 2.0, "max_bin": 256}' .venv/bin/python work/train_xgb.py T_tune19_s$S full; done
echo T19DONE
