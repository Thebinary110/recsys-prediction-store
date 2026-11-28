#!/bin/bash
# seed-averaging check: xgb3 (hard) and its distilled student (SOFT .75), seeds 1 and 2, both folds, validation only
D4="X2=x2 DROP=feature5,feature18,feature24,feature23"
for D in 27 28; do for S in 1 2; do
  env $D4 VALDAY=2026-10-$D SEED=$S .venv/bin/python work/train_xgb.py xgb3_s${S}_$D
  env $D4 VALDAY=2026-10-$D SEED=$S SOFT=0.75 TEACHER=work/cache/teacher_fc_$D.npy .venv/bin/python work/train_xgb.py fc75_s${S}_$D
done; done
echo SEEDSDONE
