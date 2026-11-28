#!/bin/bash
# cold-creator specialist experiment: bl1 members on fold 27 + specialist on both folds (xgb3 config)
B="X2=x2 DROP=feature5,feature18,feature24,feature23"
env X2=x2 DROP=feature5,feature18,feature24,feature23 VALDAY=2026-10-27 .venv/bin/python work/train_lgb.py lgb3_27 > runs_lgb3_27.stdout 2>&1 &
EPOCHS=4 DROPOUT=0.3 WD=1e-3 .venv/bin/python work/train_nn.py nn3_chk28
EPOCHS=4 DROPOUT=0.3 WD=1e-3 VALDAY=2026-10-27 .venv/bin/python work/train_nn.py nn3_27
env X2=x2 DROP=feature5,feature18,feature24,feature23 VALDAY=2026-10-27 COLD=1100 .venv/bin/python work/train_xgb.py cold_27
env X2=x2 DROP=feature5,feature18,feature24,feature23 VALDAY=2026-10-28 COLD=1100 .venv/bin/python work/train_xgb.py cold_28
env X2=x2 DROP=feature5,feature18,feature24,feature23 VALDAY=2026-10-27 PARAMS='{"max_depth":10,"learning_rate":0.02,"colsample_bytree":0.2,"min_child_weight":100,"reg_lambda":50}' .venv/bin/python work/train_xgb.py xgb5_27
wait; echo ALLDONE
