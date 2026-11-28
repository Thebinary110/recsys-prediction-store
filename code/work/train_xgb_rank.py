"""Pairwise ranking objective (RankNet / rank:pairwise) aimed at global AUC: training rows are shuffled into random
groups of G rows and the loss compares watched vs unwatched rows inside each group (a sampled version of the AUC pair
set). Prediction is still one score per row from its own features. Usage: train_xgb_rank.py <name>; env X2, G, PAIRS."""
import polars as pl, numpy as np, xgboost as xgb, sys, os, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; out = f"runs/{name}"; os.makedirs(out, exist_ok=True); X2 = os.environ.get("X2", "x2"); G = int(os.environ.get("G", 2000))
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc(f"work/cache/train_{X2}.feather")], how="horizontal")
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"}; feats = [c for c in T.columns if c not in drop]
va = (T["date"] == T["date"].max()).to_numpy(); y = T["watched"].to_numpy(); X = T.select(feats).to_numpy().astype(np.float32); del T
tri = np.random.RandomState(0).permutation(np.where(~va)[0]); qid = np.arange(len(tri)) // G
dtr = xgb.QuantileDMatrix(X[tri], y[tri], qid=qid); Xv = X[va]; del X
P = dict(objective="rank:pairwise", tree_method="hist", device="cuda", learning_rate=0.05, max_depth=8, min_child_weight=50, subsample=0.8, colsample_bytree=0.3, reg_lambda=20, max_bin=256,
         lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=int(os.environ.get("PAIRS", 8)))
m = xgb.train(P, dtr, 1600); best = (0, 0)
for it in (400, 800, 1200, 1600):
    p = np.concatenate([m.inplace_predict(Xv[i:i + 200000], iteration_range=(0, it)) for i in range(0, len(Xv), 200000)]); a = roc_auc_score(y[va], p); log(f"iter {it} val AUC {a:.5f}")
    if a > best[0]: best = (a, it); np.save(f"{out}/val_pred.npy", p)
log(f"VAL AUC {best[0]:.5f} best_iter {best[1]}")
