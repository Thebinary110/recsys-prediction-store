"""#39 global pairwise RankNet (USER plan): XGBoost rank:pairwise, the whole training pool = ONE query (no request groups), sampled pairs
(lambdarank_pair_method=mean, PAIRS per row), novec row features, tune15 tree shape. Row-only: one score per row from its own features.
usage: rank_global.py <name> ; env FOLD=27|28|g, PAIRS (1), NORM (1 = library defaults, 0 = lambdarank_normalization / score_normalization off), SEED.
Validation AUC is logged every 250 rounds; the FINAL round is the reported number (no selection on the validation day)."""
import polars as pl, numpy as np, xgboost as xgb, sys, os, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; out = f"runs/{name}"; os.makedirs(out, exist_ok=True); F = os.environ.get("FOLD", "28"); x2 = "x2g" if F == "g" else "x2"; NORM = int(os.environ.get("NORM", 1)); ROUNDS = int(os.environ.get("ROUNDS", 1500))
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc(f"work/cache/train_{x2}.feather")], how="horizontal"); d = T["date"].to_numpy(); y = T["watched"].to_numpy().astype(np.float32)
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"} | set(open("loop/novec_drop.txt").read().strip().split(",")); feats = [c for c in T.columns if c not in drop]
vd = np.datetime64("2026-10-27" if F == "27" else "2026-10-28"); tr = d < vd
if F == "g": tr &= d != np.datetime64("2026-10-27")
va = d == vd; X = T.select(feats).to_numpy().astype(np.float32); del T
P = dict(objective="rank:pairwise", tree_method="hist", device="cuda", learning_rate=0.05, max_depth=8, min_child_weight=200.0, subsample=0.9, colsample_bytree=0.4, reg_lambda=20.0, reg_alpha=2.0, max_bin=256,
         lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=int(os.environ.get("PAIRS", 1)), seed=int(os.environ.get("SEED", 0)))
if not NORM: P.update(lambdarank_normalization=False, lambdarank_score_normalization=False)
dtr = xgb.QuantileDMatrix(X[tr], y[tr], qid=np.zeros(int(tr.sum()), np.int64), max_bin=256); dva = xgb.DMatrix(X[va]); del X
log(f"fold {F} train rows {tr.sum()} val rows {va.sum()} | one global query | pairs/row {P['lambdarank_num_pair_per_sample']} | normalisation {'default' if NORM else 'off'}")
m = xgb.train(P, dtr, ROUNDS)
import json; log("effective objective config:", json.loads(m.save_config())["learner"]["objective"])
for it in range(250, ROUNDS + 1, 250):
    p = m.predict(dva, iteration_range=(0, it)); log(f"round {it} val AUC {roc_auc_score(y[va], p):.5f}")
np.save(f"{out}/val_pred.npy", p); log(f"VAL AUC {roc_auc_score(y[va], p):.5f} (final round)")
