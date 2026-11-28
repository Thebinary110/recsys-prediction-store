#!/bin/bash
# cold-post residual retrieval: build features, then tune15 config with rr_* on 27, 28, gap (seed 0; seeds 1-2 follow only if seed 0 passes)
set -e
DEMEAN=1 SUF=rd .venv/bin/python work/prep_rr.py
P='{"max_depth": 8, "min_child_weight": 200.0, "subsample": 0.9, "colsample_bytree": 0.4, "colsample_bynode": 1.0, "reg_lambda": 20.0, "reg_alpha": 2.0, "gamma": 0.0, "max_bin": 256}'
for D in 27 28; do env X2=x2rd DROP=feature5,feature18,feature24,feature23 VALDAY=2026-10-$D SEED=0 PARAMS="$P" .venv/bin/python work/train_xgb.py rd15_$D; done
env X2=x2rdg DROP=feature5,feature18,feature24,feature23 VALDAY=2026-10-28 SKIPDAY=2026-10-27 SEED=0 PARAMS="$P" .venv/bin/python work/train_xgb.py g_rd15_s0
echo RDDONE
