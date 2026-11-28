#!/bin/bash
# pre-registered order: t15 -> nv (params = winner) -> bag (3 seeds of best) -> x7 (best config on xr7, 3 seeds). Never submits.
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/xr/out.txt; L=loop/xr/ledger.md
P15='{"max_depth": 8, "min_child_weight": 200.0, "subsample": 0.9, "colsample_bytree": 0.4, "colsample_bynode": 1.0, "reg_lambda": 20.0, "reg_alpha": 2.0, "gamma": 0.0, "max_bin": 256}'
NV=feature5,feature18,feature24,feature23,$(cat loop/novec_drop.txt)
ev(){ echo "== $(date '+%F %T') eval $*" >> $O; env "${@:3}" .venv/bin/python loop/xr/xeval.py $1 $2 >> $O 2>&1; tail -1 $O | grep -q ACCEPT; }
log(){ echo "- $(date '+%H:%M') $*" >> $L; }
loop/xr/xfold.sh t15 0 PARAMS="$P15" >> $O 2>&1 || exit 1
if ev t15 xr8; then PP="$P15"; log "#1 t15 ACCEPT: $(grep -A2 'eval t15' $O | tail -2 | tr '\n' ' ')"; else PP='{}'; log "#1 t15 REJECT: $(grep -A3 'eval t15' $O | tail -3 | tr '\n' ' ')"; fi
loop/xr/xfold.sh nv 0 PARAMS="$PP" DROP="$NV" >> $O 2>&1 || exit 1
if ev nv xr8; then BEST=nv; BD="$NV"; log "#2 nv ACCEPT: $(grep -A3 'eval nv' $O | tail -3 | tr '\n' ' ')"
else BD=feature5,feature18,feature24,feature23; [ "$PP" = "$P15" ] && BEST=t15 || BEST=""; log "#2 nv REJECT: $(grep -A3 'eval nv' $O | tail -3 | tr '\n' ' ')"; fi
# 3: bag of best xr8 config (if nothing accepted, bag the original xr8 config = seeds of the plain xgb3 params)
B=${BEST:-x8}; [ -z "$BEST" ] && loop/xr/xfold.sh x8 0 >> $O 2>&1
loop/xr/xfold.sh $B "1 2" PARAMS="$PP" DROP="$BD" >> $O 2>&1 || exit 1
if ev $B xr8; then log "#3 bag($B, 3 seeds) ACCEPT: $(tail -3 $O | tr '\n' ' ')"; B8=$B; else log "#3 bag($B) REJECT: $(tail -3 $O | tr '\n' ' ')"; B8=""; fi
# 4: same config on the xr7 member (x9xr), 3 seeds, measured on top of the accepted xr8 variant
loop/xr/xfold.sh x7 "0 1 2" X2=x9xr PARAMS="$PP" DROP="$BD" >> $O 2>&1 || exit 1
if ev x7 xr7 BASE8=$B8; then log "#4 x7 ACCEPT (base8=$B8): $(tail -3 $O | tr '\n' ' ')"; else log "#4 x7 REJECT (base8=$B8): $(tail -3 $O | tr '\n' ' ')"; fi
log "queue done"; echo QUEUE_DONE >> $O
