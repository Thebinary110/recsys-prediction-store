#!/bin/bash
# xrb5 = xrb4 with the xr8 slot as a 3-seed bag (xr8f + seeds 1,2 full refits). HELD, never submits.
cd $HOME/Desktop/kca-data_eng/sharechat
for S in 1 2; do [ -f subs/XR_x8f_s$S.csv ] || X2=x10xr DROP=feature5,feature18,feature24,feature23 SEED=$S .venv/bin/python work/train_xgb.py XR_x8f_s$S full > runs_xr8f_s$S.stdout 2>&1 || { echo FAIL $S; exit 1; }; done
.venv/bin/python loop/xr/blend_xrb5.py
