#!/bin/bash
# xgb5 hard seeds 3-5 (both folds) so Candidate A can be rebuilt from fully disjoint seed sets; sensitivity check only
until grep -q SEEDS2DONE runs_seeds2.stdout; do sleep 60; done
D4="X2=x2 DROP=feature5,feature18,feature24,feature23"; P5='{"max_depth":10,"learning_rate":0.02,"colsample_bytree":0.2,"min_child_weight":100,"reg_lambda":50}'
for D in 27 28; do for S in 3 4 5; do env $D4 VALDAY=2026-10-$D SEED=$S PARAMS="$P5" .venv/bin/python work/train_xgb.py xgb5_s${S}_$D; done; done
.venv/bin/python -I - <<'P'
import numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched"]); d = T["date"].to_numpy(); yy = T["watched"].to_numpy()
for day, dd in (("2026-10-27", "27"), ("2026-10-28", "28")):
    y = yy[d == np.datetime64(day)]; rk = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y); A = lambda p: roc_auc_score(y, p); f = dd == "27"
    h3 = [rk("xgb3_f27" if f else "xgb3")] + [rk(f"xgb3_s{s}_{dd}") for s in range(1, 6)]; h5 = [rk("xgb5_27" if f else "xgb5")] + [rk(f"xgb5_s{s}_{dd}") for s in range(1, 6)]
    l, n = (rk("lgb3_27"), rk("nn3_27")) if f else (rk("lgb3"), rk("nn3")); B = lambda a, b: 0.4 * a + 0.4 * b + 0.1 * l + 0.1 * n; bl1 = A(B(h3[0], h5[0]))
    print(day, f"bl1 {bl1:.5f} | Candidate A structure from FULLY disjoint seed sets (xgb3 + xgb5 seeds 0-2 vs 3-5):", " / ".join(f"{A(B(np.mean(h3[i:i+3], 0), np.mean(h5[i:i+3], 0))):.5f} ({A(B(np.mean(h3[i:i+3], 0), np.mean(h5[i:i+3], 0))) - bl1:+.5f})" for i in (0, 3)), "| xgb5 seeds:", " ".join(f"{A(p):.5f}" for p in h5))
P
echo SEEDS3DONE
