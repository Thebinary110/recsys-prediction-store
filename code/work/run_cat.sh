#!/bin/bash
# native-categorical ablation, xgb3 config exactly (x2 incl. ten_*, DROP 4 ids, default params, seed 0), both folds
export X2=x2 DROP=feature5,feature18,feature24,feature23
for d in 27 28; do
  VALDAY=2026-10-$d .venv/bin/python work/train_xgb.py cb_base_$d
  VALDAY=2026-10-$d CAT=replace .venv/bin/python work/train_xgb.py cb_rep_$d
  VALDAY=2026-10-$d CAT=add .venv/bin/python work/train_xgb.py cb_add_$d
done
echo ALLDONE
