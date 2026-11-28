#!/bin/bash
# Candidate A (hard labels only): full refits of the extra seeds with the exact bl1 member procedure (validate on 28 Oct,
# refit on all 4 days for 1.15 x best rounds; nn3 4 epochs). Seed 0 = the original bl1 member files. HELD: never submits.
D4="X2=x2 DROP=feature5,feature18,feature24,feature23"; P5='{"max_depth":10,"learning_rate":0.02,"colsample_bytree":0.2,"min_child_weight":100,"reg_lambda":50}'
( for S in 1 2; do env $D4 SEED=$S NT=14 .venv/bin/python work/train_lgb.py A_lgb3_s$S full; done; echo LGBA ) > runs_A_lgb.stdout 2>&1 &
for S in 1 2 3 4 5 6 7; do EPOCHS=4 DROPOUT=0.3 WD=1e-3 SEED=$S .venv/bin/python work/train_nn.py A_nn3_s$S full; done
for S in 1 2; do env $D4 SEED=$S .venv/bin/python work/train_xgb.py A_xgb3_s$S full; done
for S in 1 2; do env $D4 SEED=$S PARAMS="$P5" .venv/bin/python work/train_xgb.py A_xgb5_s$S full; done
wait; echo ADONE
