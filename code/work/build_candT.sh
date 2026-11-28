#!/bin/bash
# candT = candA with the xgb3 slot replaced by tune15 (seeds 0-2): full refits (validate on 28 Oct, refit on all 4 days for 1.15 x best rounds)
for S in 0 1 2; do env X2=x2 DROP=feature5,feature18,feature24,feature23 SEED=$S PARAMS='{"max_depth": 8, "min_child_weight": 200.0, "subsample": 0.9, "colsample_bytree": 0.4, "colsample_bynode": 1.0, "reg_lambda": 20.0, "reg_alpha": 2.0, "gamma": 0.0, "max_bin": 256}' .venv/bin/python work/train_xgb.py T_tune15_s$S full; done
echo TDONE
