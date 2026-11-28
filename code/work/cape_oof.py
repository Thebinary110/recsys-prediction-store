"""CAPE stage 1: out-of-fold xgb3 scores for TRAINING rows of one fold (days < VALDAY), cross-fitted by user (raw feature5):
4 user groups; each group's rows are scored by an xgb3 trained on the other 3 groups (same days). The validation day is never
used. Rounds fixed to the fold xgb3 early-stopping count (27 Oct 411, 28 Oct 568) (the same round count the baseline xgb3 uses); no validation rows are scored or fitted here.
Output: runs/cape_oof_<day>/oof.npy (aligned with train rows where date < VALDAY)."""
import polars as pl, numpy as np, xgboost as xgb, os, sys, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
VALDAY = sys.argv[1]; ITERS = int(sys.argv[2]); out = f"runs/cape_oof_{VALDAY[-2:]}"; os.makedirs(out, exist_ok=True)
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x2.feather")], how="horizontal")
tr = (T["date"].to_numpy() < np.datetime64(VALDAY)); T = T.filter(pl.Series(tr))
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"}
feats = [c for c in T.columns if c not in drop]; y = T["watched"].to_numpy(); X = T.select(feats).to_numpy().astype(np.float32); del T
u = pl.read_parquet("data/train.parquet", columns=["feature5"])["feature5"].filter(pl.Series(tr))
g = (u.hash(seed=7).to_numpy() % 4).astype(int)
P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", learning_rate=0.03, max_depth=8, min_child_weight=50, subsample=0.8,
         colsample_bytree=0.3, reg_lambda=20, max_bin=256, seed=0)
oof = np.zeros(len(y), np.float32)
for k in range(4):
    m = xgb.train(P, xgb.QuantileDMatrix(X[g != k], y[g != k], feature_names=feats), ITERS)
    oof[g == k] = m.inplace_predict(X[g == k]); log(f"group {k}: rows {(g == k).sum()} AUC {roc_auc_score(y[g == k], oof[g == k]):.5f}")
np.save(f"{out}/oof.npy", oof); log(f"OOF AUC all training rows {roc_auc_score(y, oof):.5f} (rows {len(y)})")
