#!/bin/bash
# (3) drift / id-handling variants on both folds, then (1) tuning search on 27 Oct + top-3 confirmation on 28 Oct
D4="X2=x2 DROP=feature5,feature18,feature24,feature23"
TEN=$(.venv/bin/python -I -c "import polars as pl; print(','.join(c for c in pl.read_ipc_schema('work/cache/train_x2.feather') if c.startswith('ten_')))")
PRIOR=10 SUF=p10 .venv/bin/python work/prep2.py > runs_prep_p10.stdout 2>&1 && PRIOR=100 SUF=p100 .venv/bin/python work/prep2.py > runs_prep_p100.stdout 2>&1 &
for D in 27 28; do
  env X2=x2 DROP=feature5,feature18,feature24,feature23,$TEN VALDAY=2026-10-$D .venv/bin/python work/train_xgb.py v_noten_$D
  env $D4 TENNORM=1 VALDAY=2026-10-$D .venv/bin/python work/train_xgb.py v_tennorm_$D
  env $D4 NEG2NAN=1 VALDAY=2026-10-$D .venv/bin/python work/train_xgb.py v_neg2nan_$D
done
wait
for D in 27 28; do for P in p10 p100; do env X2=x2$P DROP=feature5,feature18,feature24,feature23 VALDAY=2026-10-$D .venv/bin/python work/train_xgb.py v_prior${P}_$D; done; done
echo VARDONE
N=$(.venv/bin/python -I -c "import json; print(len(json.load(open('work/tune_configs.json'))))")
for i in $(seq 0 $((N - 1))); do
  P=$(.venv/bin/python -I -c "import json; print(json.dumps(json.load(open('work/tune_configs.json'))[$i]))")
  env $D4 VALDAY=2026-10-27 PARAMS="$P" .venv/bin/python work/train_xgb.py tune${i}_27
done
TOP=$(.venv/bin/python -I -c "
import re
r=[]
for i in range($N):
    t=open(f'runs/tune{i}_27/log.txt').read(); r.append((float(re.findall(r'VAL AUC ([0-9.]+)', t)[-1]), i))
print(' '.join(str(i) for a, i in sorted(r, reverse=True)[:3]))")
echo "TOP3 on 27 Oct: $TOP"
for i in $TOP; do
  P=$(.venv/bin/python -I -c "import json; print(json.dumps(json.load(open('work/tune_configs.json'))[$i]))")
  env $D4 VALDAY=2026-10-28 PARAMS="$P" .venv/bin/python work/train_xgb.py tune${i}_28
done
echo TUNEDONE
