"""LightGBM baseline. Validation = last training day (time split, like train -> test). Usage: train_lgb.py <name> [full]
Writes runs/<name>/{log.txt, val_pred.npy, model.txt} and, with `full`, subs/<name>.csv from a model refit on all days."""
import polars as pl, numpy as np, lightgbm as lgb, json, sys, os, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; full = len(sys.argv) > 2; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
meta = json.load(open("work/cache/meta.json")); T = pl.read_ipc("work/cache/train.feather")
X2 = os.environ.get("X2", "")
if X2: T = pl.concat([T, pl.read_ipc(f"work/cache/train_{X2}.feather")], how="horizontal")
if os.environ.get("VALDAY"):                    # rolling fold: keep days <= VALDAY, validate on VALDAY
    import datetime as _d; T = T.filter(T["date"] <= _d.date.fromisoformat(os.environ["VALDAY"]))
    if os.environ.get("SKIPDAY"): T = T.filter(T["date"] != _d.date.fromisoformat(os.environ["SKIPDAY"]))   # gap fold
drop = {"watched", "date", "request_id", "id", "wday"} | set(filter(None, os.environ.get("DROP", "").split(",")))
cats = [c for c in meta["strs"] if 2 < meta["cat_info"][c]["vocab"] <= 3000 and c not in drop]           # low/mid-cardinality as categorical
feats = [c for c in T.columns if c not in drop]
va = (T["date"] == T["date"].max()).to_numpy(); ytrue = T["watched"].to_numpy(); SOFT = float(os.environ.get("SOFT", 0))
y = ((1 - SOFT) * ytrue + SOFT * np.load(os.environ["TEACHER"])).astype(np.float32) if SOFT else ytrue   # distillation targets on train rows
X = T.select(feats).to_numpy().astype(np.float32); del T
log(f"rows {len(y)} feats {len(feats)} cats {len(cats)} val rows {va.sum()} val rate {y[va].mean():.4f}")
P = dict(objective="binary", learning_rate=0.05, num_leaves=127, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.4,
         reg_lambda=5.0, max_bin=255, cat_smooth=50, verbose=-1, num_threads=int(os.environ.get("NT", 18)))
P["seed"] = int(os.environ.get("SEED", 0))        # seed 0 = LightGBM defaults for the derived bagging / feature seeds of the original run
if P["seed"] == 0: P.pop("seed")
P.update(json.loads(os.environ.get("PARAMS", "{}")))
if SOFT: P["objective"] = "cross_entropy"
dtr = lgb.Dataset(X[~va], y[~va], feature_name=feats, categorical_feature=cats, free_raw_data=False); dva = lgb.Dataset(X[va], ytrue[va], reference=dtr)
m = lgb.train(P, dtr, 4000, valid_sets=[dva], callbacks=[lgb.early_stopping(150), lgb.log_evaluation(100)], feval=lambda p, d: ("auc", roc_auc_score(d.get_label(), p), True))
p = m.predict(X[va]); auc = roc_auc_score(ytrue[va], p); log(f"VAL AUC {auc:.5f} best_iter {m.best_iteration}")
np.save(f"{out}/val_pred.npy", p); m.save_model(f"{out}/model.txt")
imp = sorted(zip(m.feature_importance("gain"), feats), reverse=True)[:40]; log("top gain:", ", ".join(f"{f}={g:.0f}" for g, f in imp))
if full:
    m2 = lgb.train(P, lgb.Dataset(X, y, feature_name=feats, categorical_feature=cats), int(m.best_iteration * 1.15))
    S = pl.read_ipc("work/cache/test.feather")
    if X2: S = pl.concat([S, pl.read_ipc(f"work/cache/test_{X2}.feather")], how="horizontal")
    if True: ps = m2.predict(S.select(feats).to_numpy().astype(np.float32))
    os.makedirs("subs", exist_ok=True); pl.DataFrame({"id": S["id"], "watched": ps}).write_csv(f"subs/{name}.csv"); log(f"wrote subs/{name}.csv rows {len(ps)} mean {ps.mean():.4f}")
