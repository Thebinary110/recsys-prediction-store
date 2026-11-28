"""ELIGIBLE TRACK: CatBoost (GPU) with native categorical statistics, rows in time order (has_time) so the statistics of
a row only use earlier rows. Usage: train_cb.py <name> [full]; env X2, ITERS."""
import polars as pl, numpy as np, json, sys, os, datetime as dt
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; full = len(sys.argv) > 2; out = f"runs/{name}"; os.makedirs(out, exist_ok=True); X2 = os.environ.get("X2", "x2")
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
meta = json.load(open("work/cache/meta.json")); cats = [c for c in meta["strs"] if c != "feature5" and meta["cat_info"][c]["vocab"] > 1]
def load(n):
    T = pl.concat([pl.read_ipc(f"work/cache/{n}.feather"), pl.read_ipc(f"work/cache/{n}_{X2}.feather")], how="horizontal")
    return T.with_columns(pl.read_parquet(f"data/{n}.parquet", columns=["feature1"])["feature1"].dt.epoch("ms").alias("_t"))
T = load("train").sort("_t"); drop = {"watched", "date", "request_id", "id", "wday", "feature5", "_t"}; feats = [c for c in T.columns if c not in drop]
ci = [feats.index(c) for c in cats]; y = T["watched"].to_numpy(); va = (T["date"] == T["date"].max()).to_numpy()
def pool(df, yy=None):
    import pandas as pd
    X = df.select(feats).to_pandas(); X[cats] = X[cats].astype(str); return Pool(X, yy, cat_features=cats)
P = dict(loss_function="Logloss", eval_metric="AUC", task_type="GPU", learning_rate=0.05, depth=8, l2_leaf_reg=10, border_count=128, has_time=True, max_ctr_complexity=2, verbose=200, random_seed=0)
ITERS = int(os.environ.get("ITERS", 0))
if not ITERS:
    m = CatBoostClassifier(iterations=4000, od_type="Iter", od_wait=200, **P).fit(pool(T.filter(pl.Series(~va)), y[~va]), eval_set=pool(T.filter(pl.Series(va)), y[va]))
    p = m.predict_proba(pool(T.filter(pl.Series(va))))[:, 1]; log(f"VAL AUC {roc_auc_score(y[va], p):.5f} best_iter {m.get_best_iteration()}"); np.save(f"{out}/val_pred.npy", p); ITERS = int(m.get_best_iteration() * 1.15) + 1; del m
if full:
    m = CatBoostClassifier(iterations=ITERS, **P).fit(pool(T, y)); del T; S = load("test"); ps = m.predict_proba(pool(S))[:, 1]
    np.save(f"{out}/test_pred.npy", ps); pl.DataFrame({"id": S["id"], "watched": ps}).write_csv(f"subs/{name}.csv"); log(f"wrote subs/{name}.csv mean {ps.mean():.4f}")
