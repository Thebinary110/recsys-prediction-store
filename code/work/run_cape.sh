#!/bin/bash
until grep -q OOFDONE runs_cape_oof.stdout; do sleep 30; done
.venv/bin/python work/train_cape.py 2026-10-27 xgb3_f27 xgb5_27 lgb3_27 nn3_27
.venv/bin/python work/train_cape.py 2026-10-28 xgb3 xgb5 lgb3 nn3
echo CAPEDONE
