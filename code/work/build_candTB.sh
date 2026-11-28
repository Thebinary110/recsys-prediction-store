#!/bin/bash
# Distilled seed bags for test (seed 0 = existing d75_*): xgb3/xgb5/lgb3 seeds 1-2, nn3 seeds 1-7, same settings as build_eb5.sh. Never submits.
until ! pgrep -f "build_candT19[.]sh" >/dev/null; do sleep 60; done
D4="X2=x2 DROP=feature5,feature18,feature24,feature23"; TF=work/cache/teacher_fc_full.npy
I3=$(grep -o "best_iter [0-9]*" runs/fc_s0.75_28/log.txt | tail -1 | cut -d' ' -f2); I5=$(grep -o "best_iter [0-9]*" runs/fc_xgb5_28/log.txt | tail -1 | cut -d' ' -f2)
for S in 1 2; do
  env $D4 SOFT=0.75 TEACHER=$TF SEED=$S ITERS=$((I3 * 115 / 100)) .venv/bin/python work/train_xgb.py d75_xgb3_s$S full
  env $D4 SOFT=0.75 TEACHER=$TF SEED=$S ITERS=$((I5 * 115 / 100)) PARAMS='{"max_depth":10,"learning_rate":0.02,"colsample_bytree":0.2,"min_child_weight":100,"reg_lambda":50}' .venv/bin/python work/train_xgb.py d75_xgb5_s$S full
  env $D4 SOFT=0.75 TEACHER=$TF SEED=$S .venv/bin/python work/train_lgb.py d75_lgb3_s$S full
done
for S in 1 2 3 4 5 6 7; do EPOCHS=4 DROPOUT=0.3 WD=1e-3 SOFT=0.75 TEACHER=$TF SEED=$S .venv/bin/python work/train_nn.py d75_nn3_s$S full; done
echo TBDONE
