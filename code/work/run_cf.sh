#!/bin/bash
.venv/bin/python work/prep_cf.py || exit 1
for D in 27 28; do env X2=x16 DROP=feature5,feature18,feature24,feature23 VALDAY=2026-10-$D .venv/bin/python work/train_xgb.py cf_$D; done
echo CFDONE
