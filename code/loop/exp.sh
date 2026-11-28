#!/bin/bash
# one loop iteration: screen (seed 0) -> if SCREEN PASS, confirm (seeds 1 2). usage: loop/exp.sh <tag> <slot> [env...]
TAG=$1; SLOT=$2; shift 2; mkdir -p loop/out; O=loop/out/$TAG.txt
echo "== $(date '+%F %T') $TAG $SLOT $*" >> $O
loop/fold.sh $TAG "0" $SLOT "$@" >> $O 2>&1 || { echo "RUN FAILED" >> $O; exit 1; }
.venv/bin/python loop/eval.py $TAG $SLOT >> $O 2>&1
if grep -q "SCREEN PASS" $O; then
  loop/fold.sh $TAG "1 2" $SLOT "$@" >> $O 2>&1 || { echo "RUN FAILED" >> $O; exit 1; }
  .venv/bin/python loop/eval.py $TAG $SLOT >> $O 2>&1
fi
echo "== done $(date '+%F %T')" >> $O
