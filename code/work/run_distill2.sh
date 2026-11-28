#!/bin/bash
# distil the other three bl1 members on the forward-chained targets, a = 0.75 fixed, both folds, validation only
D4="X2=x2 DROP=feature5,feature18,feature24,feature23"
for D in 27 28; do
  env $D4 VALDAY=2026-10-$D SOFT=0.75 TEACHER=work/cache/teacher_fc_$D.npy .venv/bin/python work/train_lgb.py fc_lgb3_$D > runs_fc_lgb3_$D.stdout 2>&1 &
  EPOCHS=4 DROPOUT=0.3 WD=1e-3 VALDAY=2026-10-$D SOFT=0.75 TEACHER=work/cache/teacher_fc.npy .venv/bin/python work/train_nn.py fc_nn3_$D
  env $D4 VALDAY=2026-10-$D SOFT=0.75 TEACHER=work/cache/teacher_fc_$D.npy PARAMS='{"max_depth":10,"learning_rate":0.02,"colsample_bytree":0.2,"min_child_weight":100,"reg_lambda":50}' .venv/bin/python work/train_xgb.py fc_xgb5_$D
done
wait; echo D2DONE
