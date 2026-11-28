#!/bin/bash
# Round 4 queue (pre-registered in loop/ledger.md #16-18 and loop/xr/ledger.md #5-6). One ShareChat GPU job at a time. Never submits.
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue7.log; L=loop/ledger.md; XL=loop/xr/ledger.md
NV=feature5,feature18,feature24,feature23,$(cat loop/novec_drop.txt)
P5='{"max_depth":10,"learning_rate":0.02,"colsample_bytree":0.2,"min_child_weight":100,"reg_lambda":50}'
log(){ echo "- $(date '+%m-%d %H:%M') $*" >> $1; }
ev(){ echo "== $(date '+%F %T') eval $1 $2" >> $O; BASEHARD=novec .venv/bin/python loop/eval.py $1 $2 >> $O 2>&1; tail -4 $O | tr '\n' ' '; }
elig(){ # tag slot params
  loop/fold.sh $1 0 $2 PARAMS="$3" DROP="$NV" >> $O 2>&1 || { log $L "#$4 $1 RUN FAILED"; return; }
  R=$(ev $1 $2); if echo "$R" | grep -q "SCREEN PASS"; then log $L "#$4 $1 SCREEN PASS: $R"
    loop/fold.sh $1 "1 2" $2 PARAMS="$3" DROP="$NV" >> $O 2>&1; R=$(ev $1 $2); log $L "#$4 $1 CONFIRM: $R"
  else log $L "#$4 $1 SCREEN FAIL -> REJECT: $R"; fi; }
elig dnov dist '{}' 16
elig x5nov x5 "$P5" 17
elig dx5nov dx5 "$P5" 18
# non-eligible: ExcelFormer seed 1 (bag with existing seed 0), then 9 epochs
mkdir -p runs; ln -sfn xf_27 runs/XR_xfs_s0_27; ln -sfn xf1 runs/XR_xfs_s0_28
xf(){ # name extra-env...
  N=$1; shift; for F in 27 28; do [ -f runs/${N}_$F/val_pred.npy ] && continue; VD=""; [ $F = 27 ] && VD="VALDAY=2026-10-27"
    env $VD "$@" .venv/bin/python work/train_excelformer.py ${N}_$F >> $O 2>&1 || return 1; echo "$(date '+%F %T') ${N}_$F $(tail -1 runs/${N}_$F/log.txt)" >> $O; done; }
xev(){ echo "== $(date '+%F %T') xeval $1 $2" >> $O; BASE8=x8 .venv/bin/python loop/xr/xeval.py $1 $2 >> $O 2>&1; tail -3 $O | tr '\n' ' '; }
if xf XR_xfs_s1 SEED=1; then log $XL "#5 xfs (seeds 0+1): $(xev xfs xf)"; else log $XL "#5 xfs RUN FAILED"; fi
if xf XR_xfe9_s0 EPOCHS=9; then log $XL "#6 xfe9: $(xev xfe9 xf)"; else log $XL "#6 xfe9 RUN FAILED"; fi
echo QUEUE7_DONE >> $O
