#!/bin/bash
# Final refit of the distilled ensemble (SOFT 0.75, forward-chained teacher) -> subs/eb5.csv. HELD: this script never submits.
set -e
D4="X2=x2 DROP=feature5,feature18,feature24,feature23"; TF=work/cache/teacher_fc_full.npy
.venv/bin/python work/teacher_fc28.py
I3=$(grep -o "best_iter [0-9]*" runs/fc_s0.75_28/log.txt | tail -1 | cut -d' ' -f2); I5=$(grep -o "best_iter [0-9]*" runs/fc_xgb5_28/log.txt | tail -1 | cut -d' ' -f2)
env $D4 SOFT=0.75 TEACHER=$TF .venv/bin/python work/train_lgb.py d75_lgb3 full > runs_d75_lgb3.stdout 2>&1 &
EPOCHS=4 DROPOUT=0.3 WD=1e-3 SOFT=0.75 TEACHER=$TF .venv/bin/python work/train_nn.py d75_nn3 full
env $D4 SOFT=0.75 TEACHER=$TF ITERS=$((I3 * 115 / 100)) .venv/bin/python work/train_xgb.py d75_xgb3 full
env $D4 SOFT=0.75 TEACHER=$TF ITERS=$((I5 * 115 / 100)) PARAMS='{"max_depth":10,"learning_rate":0.02,"colsample_bytree":0.2,"min_child_weight":100,"reg_lambda":50}' .venv/bin/python work/train_xgb.py d75_xgb5 full
wait
.venv/bin/python -I - <<'P'
import polars as pl, numpy as np
from scipy.stats import rankdata
s = pl.read_csv("data/sample_submission.csv"); N = len(s); W = {"d75_xgb3": .4, "d75_xgb5": .4, "d75_lgb3": .1, "d75_nn3": .1}; p = np.zeros(N)
for n, w in W.items():
    d = pl.read_csv(f"subs/{n}.csv"); assert d.columns == ["id", "watched"] and (d["id"] == s["id"]).all() and np.isfinite(d["watched"].to_numpy()).all(), n
    p += w * rankdata(d["watched"].to_numpy()) / N; print(n, f"mean {d['watched'].mean():.4f}")
pl.DataFrame({"id": s["id"], "watched": p}).write_csv("subs/eb5_distilled_only.csv")     # all-four-distilled (validation +0.00020 / +0.00021, CI touches 0)
bl = pl.read_csv("subs/bl1.csv"); assert (bl["id"] == s["id"]).all()
p = 0.5 * bl["watched"].to_numpy() + 0.5 * p   # bl1.csv already holds the rank blend; no re-ranking, exactly as validated                 # validated candidate: hard + distilled, half weight each (+0.00034 both folds)
pl.DataFrame({"id": s["id"], "watched": p}).write_csv("subs/eb5.csv"); c = pl.read_csv("subs/eb5.csv"); v = c["watched"].to_numpy()
assert c.columns == list(s.columns) and len(c) == N == 1037090 and (c["id"] == s["id"]).all() and c["id"].n_unique() == N and np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
b = pl.read_csv("subs/bl1.csv")["watched"].to_numpy(); print(f"eb5 OK rows {N} range [{v.min():.6f}, {v.max():.6f}]; spearman vs bl1 {np.corrcoef(rankdata(v), rankdata(b))[0, 1]:.4f}")
P
echo EB5DONE
