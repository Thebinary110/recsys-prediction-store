#!/bin/bash
# non-eligible #10 x8six (re-run after the loader fix): seeds 3-5 of the xr8 config, then 6-seed vs 3-seed bag in the xrb5 blend
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue27.log
loop/capped.sh 40 nice loop/xr/xfold.sh x8 "3 4 5" >> $O 2>&1 || { echo FAIL_X8 >> $O; tail -3 runs_err_xr_x8.txt | cut -c1-300 >> $O; exit 1; }
echo "== x8six: xr8 slot 6 seeds vs 3 seeds" >> $O; BASE8=x8a nice .venv/bin/python loop/xr/xeval.py x8 xr8 2>&1 | grep -v Warn >> $O; echo X8SIX_DONE >> $O
