#!/bin/bash
# seed bags for the two single-run members (nn3: seeds 1-7, lgb3: seeds 1-2), hard + distilled, both folds; validation only
D4="X2=x2 DROP=feature5,feature18,feature24,feature23"
( for D in 27 28; do for S in 1 2; do
    env $D4 VALDAY=2026-10-$D SEED=$S NT=14 .venv/bin/python work/train_lgb.py lgb3_s${S}_$D
    env $D4 VALDAY=2026-10-$D SEED=$S NT=14 SOFT=0.75 TEACHER=work/cache/teacher_fc_$D.npy .venv/bin/python work/train_lgb.py fclgb_s${S}_$D
  done; done; echo LGBDONE ) > runs_bag_lgb.stdout 2>&1 &
for D in 27 28; do for S in 1 2 3 4 5 6 7; do
  EPOCHS=4 DROPOUT=0.3 WD=1e-3 SEED=$S VALDAY=2026-10-$D .venv/bin/python work/train_nn.py nn3_s${S}_$D
  EPOCHS=4 DROPOUT=0.3 WD=1e-3 SEED=$S VALDAY=2026-10-$D SOFT=0.75 TEACHER=work/cache/teacher_fc.npy .venv/bin/python work/train_nn.py fcnn_s${S}_$D
done; done
wait; echo BAGDONE
