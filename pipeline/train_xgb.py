"""XGBoost (GPU hist) on the same row features. Usage: train_xgb.py <name> [full]; env X2, DROP, PARAMS, SEED."""
import polars as pl, numpy as np, xgboost as xgb, json, sys, os, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; full = len(sys.argv) > 2; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
T = pl.read_ipc("work/cache/train.feather"); X2 = os.environ.get("X2", "")
if X2: T = pl.concat([T, pl.read_ipc(f"work/cache/train_{X2}.feather")], how="horizontal")
drop = {"watched", "date", "request_id", "id", "wday"} | set(filter(None, os.environ.get("DROP", "").split(",")))
feats = [c for c in T.columns if c not in drop]; VALDAY = os.environ.get("VALDAY", "")              # rolling validation: train on days before VALDAY, validate on VALDAY
if VALDAY:
    import datetime as _d; vd = _d.date.fromisoformat(VALDAY); T = T.filter(T["date"] <= vd)
va = (T["date"] == T["date"].max()).to_numpy(); y = T["watched"].to_numpy()
HALFLIFE, LASTH = float(os.environ.get("HALFLIFE", 0)), float(os.environ.get("LASTH", 0))   # recency weighting of training rows
wtr = None
if HALFLIFE or LASTH:
    tt = pl.read_parquet("data/train.parquet", columns=["feature1"])["feature1"]
    if VALDAY: tt = tt.filter(pl.read_ipc("work/cache/train.feather", columns=["date"])["date"] <= vd)
    tt = tt.dt.epoch("ms").to_numpy() / 3.6e6; cut = tt[va].min(); age = cut - tt
    wtr = np.exp(-np.log(2) * age / HALFLIFE) if HALFLIFE else (age <= LASTH).astype(np.float64)
    wtr = (wtr / wtr[~va].mean()).astype(np.float32)
X = T.select(feats).to_numpy().astype(np.float32); del T
ytrue = y; SOFT = float(os.environ.get("SOFT", 0))
if SOFT: y = ((1 - SOFT) * ytrue + SOFT * np.load(os.environ.get("TEACHER", "work/cache/teacher_oof.npy"))).astype(np.float32)   # distillation targets (train rows only)
P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", learning_rate=0.03, max_depth=8, min_child_weight=50, subsample=0.8,
         colsample_bytree=0.3, reg_lambda=20, max_bin=256, seed=int(os.environ.get("SEED", 0)))
P.update(json.loads(os.environ.get("PARAMS", "{}")))
PSEUDO = os.environ.get("PSEUDO", "")            # self-training check: validation-day rows join training with soft pseudo-labels
if PSEUDO:
    yp = y.astype(np.float32).copy(); yp[va] = np.load(PSEUDO); dall = xgb.QuantileDMatrix(X, yp, feature_names=feats); dva = xgb.QuantileDMatrix(X[va], ytrue[va], ref=dall, feature_names=feats)
    m = xgb.train(P, dall, 1400, evals=[(dva, "val")], verbose_eval=200, early_stopping_rounds=200); p = m.predict(dva, iteration_range=(0, m.best_iteration + 1))
    log(f"PSEUDO VAL AUC {roc_auc_score(ytrue[va], p):.5f} best_iter {m.best_iteration}"); np.save(f"{out}/val_pred.npy", p); sys.exit(0)
ITERS = int(os.environ.get("ITERS", 0))            # ITERS set = lean full-data fit only (no validation matrices kept in memory)
if not ITERS:
    dtr = xgb.QuantileDMatrix(X[~va], y[~va], weight=None if wtr is None else wtr[~va], feature_names=feats); dva = xgb.QuantileDMatrix(X[va], ytrue[va], ref=dtr, feature_names=feats)
    m = xgb.train(P, dtr, 5000, evals=[(dva, "val")], early_stopping_rounds=200, verbose_eval=200)
    p = m.predict(dva, iteration_range=(0, m.best_iteration + 1)); log(f"VAL AUC {roc_auc_score(ytrue[va], p):.5f} best_iter {m.best_iteration}"); np.save(f"{out}/val_pred.npy", p)
    ITERS = int(m.best_iteration * 1.15); del dtr, dva, m
if full:
    import gc; dall = xgb.QuantileDMatrix(X, y, feature_names=feats); del X; gc.collect(); m2 = xgb.train(P, dall, ITERS); del dall; gc.collect()
    S = pl.read_ipc("work/cache/test.feather")
    if X2: S = pl.concat([S, pl.read_ipc(f"work/cache/test_{X2}.feather")], how="horizontal")
    ids = S["id"]; ps = np.concatenate([m2.inplace_predict(S[i:i + 200000].select(feats).to_numpy().astype(np.float32)) for i in range(0, len(S), 200000)])
    np.save(f"{out}/test_pred.npy", ps); pl.DataFrame({"id": ids, "watched": ps}).write_csv(f"subs/{name}.csv"); log(f"wrote subs/{name}.csv mean {ps.mean():.4f}")
