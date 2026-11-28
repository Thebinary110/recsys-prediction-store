"""CatBoost (GPU) on the same row features; same interface as work/train_xgb.py validation mode (env X2, DROP, VALDAY, SKIPDAY, SEED)."""
import polars as pl, numpy as np, sys, os, datetime as dt
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
T = pl.read_ipc("work/cache/train.feather"); X2 = os.environ.get("X2", "")
if X2: T = pl.concat([T, pl.read_ipc(f"work/cache/train_{X2}.feather")], how="horizontal")
vd = dt.date.fromisoformat(os.environ["VALDAY"]); T = T.filter(T["date"] <= vd)
if os.environ.get("SKIPDAY"): T = T.filter(T["date"] != dt.date.fromisoformat(os.environ["SKIPDAY"]))
drop = {"watched", "date", "request_id", "id", "wday"} | set(filter(None, os.environ.get("DROP", "").split(",")))
feats = [c for c in T.columns if c not in drop]; va = (T["date"] == vd).to_numpy(); y = T["watched"].to_numpy()
CC = [c for c in os.environ.get("CATCOLS", "").split(",") if c]          # raw id strings as native categorical features (host: allowed)
if CC:
    import pandas as pd
    R = pl.read_parquet("data/train.parquet", columns=CC); dd = pl.read_ipc("work/cache/train.feather", columns=["date"])["date"]
    keep = (dd <= vd) & ((dd != dt.date.fromisoformat(os.environ["SKIPDAY"])) if os.environ.get("SKIPDAY") else True); R = R.filter(keep).with_columns([pl.col(c).fill_null("NA") for c in CC])
    X = T.select(feats).to_pandas(); del T
    for c in CC: X["cat_" + c] = R[c].to_numpy()
    X[feats] = X[feats].astype(np.float32); X = X.reset_index(drop=True)
    from catboost import Pool
    ptr = Pool(X[~va], y[~va], cat_features=["cat_" + c for c in CC]); pva = Pool(X[va], y[va], cat_features=["cat_" + c for c in CC])
    m = CatBoostClassifier(iterations=4000, learning_rate=0.08, depth=8, l2_leaf_reg=10, border_count=128, task_type="GPU", eval_metric="AUC", od_type="Iter", od_wait=200,
                           random_seed=int(os.environ.get("SEED", 0)), verbose=500, max_ctr_complexity=1)
    m.fit(ptr, eval_set=pva, use_best_model=True); p = m.predict_proba(pva)[:, 1]
    log(f"CATCOLS {CC} VAL AUC {roc_auc_score(y[va], p):.5f} best_iter {m.get_best_iteration()}"); np.save(f"{out}/val_pred.npy", p); sys.exit(0)
X = T.select(feats).to_numpy().astype(np.float32); del T
m = CatBoostClassifier(iterations=4000, learning_rate=0.08, depth=8, l2_leaf_reg=10, border_count=128, task_type="GPU", eval_metric="AUC", od_type="Iter", od_wait=200,
                       random_seed=int(os.environ.get("SEED", 0)), verbose=500)
m.fit(X[~va], y[~va], eval_set=(X[va], y[va]), use_best_model=True); p = m.predict_proba(X[va])[:, 1]
log(f"VAL AUC {roc_auc_score(y[va], p):.5f} best_iter {m.get_best_iteration()}"); np.save(f"{out}/val_pred.npy", p)
