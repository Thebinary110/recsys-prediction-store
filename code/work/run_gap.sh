#!/bin/bash
# gap fold: train 25-26 Oct, score 28 Oct (27 Oct unused; 28 Oct history features from days < 27 only). All candidate members.
# (wait removed: it matched its own parent wrapper)
.venv/bin/python -I work/prep_gap.py || exit 1
G="X2=x2g DROP=feature5,feature18,feature24,feature23 VALDAY=2026-10-28 SKIPDAY=2026-10-27"; TG=work/cache/teacher_fc_gap.npy
P5='{"max_depth":10,"learning_rate":0.02,"colsample_bytree":0.2,"min_child_weight":100,"reg_lambda":50}'
( for S in 0 1 2; do env $G SEED=$S NT=12 .venv/bin/python work/train_lgb.py g_lgb3_s$S; env $G SEED=$S NT=12 SOFT=0.75 TEACHER=$TG .venv/bin/python work/train_lgb.py g_dlgb3_s$S; done; echo GLGB ) > runs_gap_lgb.stdout 2>&1 &
for S in 0 1 2 3 4 5 6 7; do
  X2=x2g EPOCHS=4 DROPOUT=0.3 WD=1e-3 SEED=$S VALDAY=2026-10-28 SKIPDAY=2026-10-27 .venv/bin/python work/train_nn.py g_nn3_s$S
  X2=x2g EPOCHS=4 DROPOUT=0.3 WD=1e-3 SEED=$S VALDAY=2026-10-28 SKIPDAY=2026-10-27 SOFT=0.75 TEACHER=work/cache/teacher_fc.npy .venv/bin/python work/train_nn.py g_dnn3_s$S
done
for S in 0 1 2; do
  env $G SEED=$S .venv/bin/python work/train_xgb.py g_xgb3_s$S; env $G SEED=$S SOFT=0.75 TEACHER=$TG .venv/bin/python work/train_xgb.py g_dxgb3_s$S
  env $G SEED=$S PARAMS="$P5" .venv/bin/python work/train_xgb.py g_xgb5_s$S; env $G SEED=$S PARAMS="$P5" SOFT=0.75 TEACHER=$TG .venv/bin/python work/train_xgb.py g_dxgb5_s$S
done
wait; echo GAPDONE
