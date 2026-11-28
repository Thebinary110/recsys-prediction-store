#!/bin/bash
# more seeds: xgb3 hard + distilled seeds 3-5; xgb5 hard + distilled seeds 1-2; both folds; validation only
D4="X2=x2 DROP=feature5,feature18,feature24,feature23"; P5='{"max_depth":10,"learning_rate":0.02,"colsample_bytree":0.2,"min_child_weight":100,"reg_lambda":50}'
for D in 27 28; do
  for S in 3 4 5; do
    env $D4 VALDAY=2026-10-$D SEED=$S .venv/bin/python work/train_xgb.py xgb3_s${S}_$D
    env $D4 VALDAY=2026-10-$D SEED=$S SOFT=0.75 TEACHER=work/cache/teacher_fc_$D.npy .venv/bin/python work/train_xgb.py fc75_s${S}_$D
  done
  for S in 1 2; do
    env $D4 VALDAY=2026-10-$D SEED=$S PARAMS="$P5" .venv/bin/python work/train_xgb.py xgb5_s${S}_$D
    env $D4 VALDAY=2026-10-$D SEED=$S SOFT=0.75 TEACHER=work/cache/teacher_fc_$D.npy PARAMS="$P5" .venv/bin/python work/train_xgb.py fc5_s${S}_$D
  done
done
echo SEEDS2DONE
