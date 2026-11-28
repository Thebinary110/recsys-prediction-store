#!/bin/bash
# equal seed controls for the two finalists: seeds 1-2 on both folds (seed 0 exists), and seeds 0-2 on the gap fold; after the gap queue
until ! pgrep -f run_gap.sh >/dev/null; do sleep 60; done
D4="X2=x2 DROP=feature5,feature18,feature24,feature23"
for i in 19 15; do
  P=$(.venv/bin/python -I -c "import json; print(json.dumps(json.load(open('work/tune_configs.json'))[$i]))")
  for D in 27 28; do for S in 1 2; do env $D4 VALDAY=2026-10-$D SEED=$S PARAMS="$P" .venv/bin/python work/train_xgb.py tune${i}_s${S}_$D; done; done
  for S in 0 1 2; do env X2=x2g DROP=feature5,feature18,feature24,feature23 VALDAY=2026-10-28 SKIPDAY=2026-10-27 SEED=$S PARAMS="$P" .venv/bin/python work/train_xgb.py g_tune${i}_s$S; done
done
echo TSEEDDONE
