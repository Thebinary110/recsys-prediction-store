#!/bin/bash
# slower-learning xgb (lr 0.01, depth 8): 1 seed hard + distilled, both folds, after the queued seed runs
until grep -q SEEDS3DONE runs_seeds3.stdout; do sleep 60; done
D4="X2=x2 DROP=feature5,feature18,feature24,feature23"; PL='{"learning_rate":0.01}'
for D in 27 28; do
  env $D4 VALDAY=2026-10-$D PARAMS="$PL" .venv/bin/python work/train_xgb.py xgb6_$D
  env $D4 VALDAY=2026-10-$D PARAMS="$PL" SOFT=0.75 TEACHER=work/cache/teacher_fc_$D.npy .venv/bin/python work/train_xgb.py fc6_$D
done
echo LRDONE
