#!/bin/bash
# rerun configs that crashed on max_bin, after run_round.sh finishes; then redo the top-3 confirmation on 28 Oct
until ! pgrep -f run_round.sh >/dev/null; do sleep 60; done
D4="X2=x2 DROP=feature5,feature18,feature24,feature23"
for i in $(seq 0 23); do
  grep -q "VAL AUC" runs/tune${i}_27/log.txt 2>/dev/null && continue
  P=$(.venv/bin/python -I -c "import json; print(json.dumps(json.load(open('work/tune_configs.json'))[$i]))"); rm -rf runs/tune${i}_27
  env $D4 VALDAY=2026-10-27 PARAMS="$P" .venv/bin/python work/train_xgb.py tune${i}_27
done
TOP=$(.venv/bin/python -I -c "
import re
r=[(float(re.findall(r'VAL AUC ([0-9.]+)', open(f'runs/tune{i}_27/log.txt').read())[-1]), i) for i in range(24)]
print(' '.join(str(i) for a, i in sorted(r, reverse=True)[:3]))")
echo "TOP3 on 27 Oct (all 24): $TOP"
for i in $TOP; do
  grep -q "VAL AUC" runs/tune${i}_28/log.txt 2>/dev/null && continue
  P=$(.venv/bin/python -I -c "import json; print(json.dumps(json.load(open('work/tune_configs.json'))[$i]))")
  env $D4 VALDAY=2026-10-28 PARAMS="$P" .venv/bin/python work/train_xgb.py tune${i}_28
done
echo REDODONE
