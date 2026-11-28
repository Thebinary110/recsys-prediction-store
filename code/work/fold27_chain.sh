#!/bin/bash
# Second-fold check of xrb4 (user request 14:50): every blend member retrained with 27 Oct held out, run one at a time.
cd $HOME/Desktop/kca-data_eng/sharechat
while pgrep -x tissues-ml-run- >/dev/null; do sleep 30; done            # wait for the ExcelFormer refit (xf1f) to finish
D=feature5,feature18,feature24,feature23; F=2026-10-27
VALDAY=$F X2=x10xr DROP=$D .venv/bin/python work/train_xgb.py xr8_27 > runs_xr8_27.stdout 2>&1
VALDAY=$F X2=x9xr  DROP=$D .venv/bin/python work/train_xgb.py xr7_27 > runs_xr7_27.stdout 2>&1
VALDAY=$F X2=x7xr  DROP=$D .venv/bin/python work/train_xgb.py xr5_27 > runs_xr5_27.stdout 2>&1
VALDAY=$F EPOCHS=4 .venv/bin/python work/train_rerank.py rr1_27 > runs_rr1_27.stdout 2>&1
VALDAY=$F .venv/bin/python work/train_excelformer.py xf_27 > runs_xf_27.stdout 2>&1
echo CHAIN_DONE >> runs_fold27_chain.done
