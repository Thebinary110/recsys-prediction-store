#!/bin/bash
# training-history alignment: xgb3 config on x17 (te_/ten_ of training rows from the fold's full training history, own request excluded)
for D in 27 28; do
  .venv/bin/python work/prep_te_full.py 2026-10-$D || exit 1
  env X2=x17kv$D DROP=feature5,feature18,feature24,feature23 VALDAY=2026-10-$D .venv/bin/python work/train_xgb.py tefk_$D
done
echo TEFDONE
