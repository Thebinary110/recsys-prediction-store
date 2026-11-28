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
    if os.environ.get("SKIPDAY"): T = T.filter(T["date"] != _d.date.fromisoformat(os.environ["SKIPDAY"]))   # gap fold
va = (T["date"] == T["date"].max()).to_numpy(); y = T["watched"].to_numpy()
COLD = int(os.environ.get("COLD", 0))          # cold-creator specialist: train only on rows whose creator (raw feature23) has < COLD rows in the training part
tm, em = ~va, va
if COLD:
    _cr = pl.read_parquet("data/train.parquet", columns=["feature23"])["feature23"]
    if VALDAY: _dd0 = pl.read_ipc("work/cache/train.feather", columns=["date"])["date"]; _cr = _cr.filter((_dd0 <= vd) & ((_dd0 != _d.date.fromisoformat(os.environ["SKIPDAY"])) if os.environ.get("SKIPDAY") else True))
    def _cold(src):                             # counts from raw ids of the rows in `src` only (no -1 pooling of rare ids)
        c = pl.DataFrame({"k": _cr.filter(pl.Series(src))}).group_by("k").agg(pl.len().alias("n"))
        return pl.DataFrame({"k": _cr}).join(c, on="k", how="left")["n"].fill_null(0).to_numpy() < COLD
    cold = _cold(~va); tm, em = ~va & cold, va & cold; coldall = _cold(np.ones(len(va), bool))
    log(f"COLD<{COLD}: cold creators in train part {_cr.filter(pl.Series(tm)).n_unique()} (null ids {int(_cr.filter(pl.Series(tm)).is_null().sum())} rows) | train rows {tm.sum()} positives {int(y[tm].sum())} | val cold rows {em.sum()} ({em.sum() / va.sum():.1%}) positives {int(y[em].sum())}")
HALFLIFE, LASTH = float(os.environ.get("HALFLIFE", 0)), float(os.environ.get("LASTH", 0))   # recency weighting of training rows
wtr = None
if HALFLIFE or LASTH:
    tt = pl.read_parquet("data/train.parquet", columns=["feature1"])["feature1"]
    if VALDAY: tt = tt.filter(pl.read_ipc("work/cache/train.feather", columns=["date"])["date"] <= vd)
    tt = tt.dt.epoch("ms").to_numpy() / 3.6e6; cut = tt[va].min(); age = cut - tt
    wtr = np.exp(-np.log(2) * age / HALFLIFE) if HALFLIFE else (age <= LASTH).astype(np.float64)
    wtr = (wtr / wtr[~va].mean()).astype(np.float32)
if os.environ.get("WEIGHTS"):                     # per-row training weights (full train length .npy), e.g. covariate-shift density ratio; opt-in
    _w = np.load(os.environ["WEIGHTS"]).astype(np.float32); _d0 = pl.read_ipc("work/cache/train.feather", columns=["date"])["date"]
    if VALDAY: _w = _w[((_d0 <= vd) & ((_d0 != _d.date.fromisoformat(os.environ["SKIPDAY"])) if os.environ.get("SKIPDAY") else True)).to_numpy()]
    wtr = (_w / _w[~va].mean()).astype(np.float32)
TENNORM = os.environ.get("TENNORM", "")          # 1: ten_* (log past-row count of an id) minus log1p(rows of history the row could see)
NEG2NAN = os.environ.get("NEG2NAN", "")          # 1: string-id code -1 (rare / unseen) -> missing
_hist = None
if TENNORM:
    _dd = T["date"].to_numpy(); _days = np.unique(_dd); _cnt = {dd_: int((_dd < dd_).sum()) for dd_ in _days}
    _hist = np.log1p(np.array([_cnt[x] for x in _dd], np.float64)).astype(np.float32)   # train row on day d: rows before d; val day: all earlier rows
X = np.empty((len(T), len(feats)), np.float32)
for _i in range(0, len(feats), 100): X[:, _i:_i + 100] = T.select(feats[_i:_i + 100]).to_numpy().astype(np.float32)   # 100 columns at a time: no float64 copy of the whole table
del T
if TENNORM:
    for j, c in enumerate(feats):
        if c.startswith("ten_"): X[:, j] -= _hist
if NEG2NAN:
    _strs = set(json.load(open("work/cache/meta.json"))["strs"])
    for j, c in enumerate(feats):
        if c in _strs: X[X[:, j] < 0, j] = np.nan
CAT = os.environ.get("CAT", "")                 # native categorical splits: "replace" = string codes become categorical; "add" = keep ordinal codes and add a categorical copy
CATS, FT = [], None
if CAT:
    _m = json.load(open("work/cache/meta.json")); CATS = [c for c in _m["strs"] if c in feats and 2 <= _m["cat_info"][c]["vocab"] <= int(os.environ.get("CATMAX", 3000))]
    _V = {c: _m["cat_info"][c]["vocab"] for c in CATS}; _J = [feats.index(c) for c in CATS]
    def ctx(M):                                 # -1 (rare / unseen in the train vocabulary) -> its own category = vocab size
        C = M[:, _J].copy(); C[~np.isfinite(C) | (C < 0)] = np.array([_V[c] for c in CATS], np.float32)[np.where(~np.isfinite(C) | (C < 0))[1]]
        if CAT == "replace": M = M.copy(); M[:, _J] = C; return M
        return np.concatenate([M, C], 1)
    if CAT == "add": feats = feats + [f"{c}_cat" for c in CATS]
    FT = ["c" if (c in CATS and CAT == "replace") or c.endswith("_cat") else "q" for c in feats]
    X = ctx(X); P_CAT = dict(max_cat_to_onehot=4, max_cat_threshold=64)
COLDSIM = float(os.environ.get("COLDSIM", 0))     # cold simulation: hide post (prob q) / creator (prob q/2) history on random warm TRAINING rows (validation untouched)
if COLDSIM and not os.environ.get("ITERS"):
    _r = np.random.default_rng(int(os.environ.get("SEED", 0)) + 777)
    for _k, _q in (("feature18", COLDSIM), ("feature23", COLDSIM / 2)):
        _jt, _jn = feats.index(f"te_{_k}"), feats.index(f"ten_{_k}"); _m = tm & (X[:, _jn] > 0) & (_r.random(len(X)) < _q)
        X[_m, _jt] = np.nan; X[_m, _jn] = 0.0; log(f"COLDSIM {_k}: hid history on {_m.sum()} training rows ({_m.sum() / tm.sum():.1%})")
ytrue = y; SOFT = float(os.environ.get("SOFT", 0))
if SOFT: y = ((1 - SOFT) * ytrue + SOFT * np.load(os.environ.get("TEACHER", "work/cache/teacher_oof.npy"))).astype(np.float32)   # distillation targets (train rows only)
LOGIT = os.environ.get("LOGIT", "")              # 1: regress the log-odds of the (soft) target with squared error instead of logistic loss on probabilities
if LOGIT: _q = np.clip(y.astype(np.float64), 1e-4, 1 - 1e-4); y = np.log(_q / (1 - _q)).astype(np.float32)
P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", learning_rate=0.03, max_depth=8, min_child_weight=50, subsample=0.8,
         colsample_bytree=0.3, reg_lambda=20, max_bin=256, seed=int(os.environ.get("SEED", 0)))
if CAT: P.update(P_CAT)
P.update(json.loads(os.environ.get("PARAMS", "{}")))
if LOGIT: P.update(objective="reg:squarederror")
PSEUDO = os.environ.get("PSEUDO", "")            # self-training check: validation-day rows join training with soft pseudo-labels
if PSEUDO:
    yp = y.astype(np.float32).copy(); yp[va] = np.load(PSEUDO); dall = xgb.QuantileDMatrix(X, yp, feature_names=feats, feature_types=FT, enable_categorical=bool(CAT)); dva = xgb.QuantileDMatrix(X[va], ytrue[va], ref=dall, feature_names=feats, feature_types=FT, enable_categorical=bool(CAT))
    m = xgb.train(P, dall, 1400, evals=[(dva, "val")], verbose_eval=200, early_stopping_rounds=200); p = m.predict(dva, iteration_range=(0, m.best_iteration + 1))
    log(f"PSEUDO VAL AUC {roc_auc_score(ytrue[va], p):.5f} best_iter {m.best_iteration}"); np.save(f"{out}/val_pred.npy", p); sys.exit(0)
ITERS = int(os.environ.get("ITERS", 0))            # ITERS set = lean full-data fit only (no validation matrices kept in memory)
if not ITERS:
    dtr = xgb.QuantileDMatrix(X[tm], y[tm], max_bin=P["max_bin"], weight=None if wtr is None else wtr[tm], feature_names=feats, feature_types=FT, enable_categorical=bool(CAT)); dva = xgb.QuantileDMatrix(X[em], ytrue[em], ref=dtr, max_bin=P["max_bin"], feature_names=feats, feature_types=FT, enable_categorical=bool(CAT))
    m = xgb.train(P, dtr, 5000, evals=[(dva, "val")], early_stopping_rounds=200, verbose_eval=200)
    if COLD: log(f"cold-segment VAL AUC {roc_auc_score(ytrue[em], m.predict(dva, iteration_range=(0, m.best_iteration + 1))):.5f}"); dva = xgb.QuantileDMatrix(X[va], ytrue[va], ref=dtr, max_bin=P["max_bin"], feature_names=feats, feature_types=FT, enable_categorical=bool(CAT))
    p = m.predict(dva, iteration_range=(0, m.best_iteration + 1)); log(f"CAT={CAT} ncat={len(CATS)} | VAL AUC {roc_auc_score(ytrue[va], p):.5f} best_iter {m.best_iteration}"); np.save(f"{out}/val_pred.npy", p)
    ITERS = int(m.best_iteration * 1.15); del dtr, dva, m
if full:
    if COLD: X, y = X[coldall], y[coldall]; log(f"full refit on cold-creator rows {len(y)} (cold = < {COLD} rows over all training days)")
    import gc; dall = xgb.QuantileDMatrix(X, y, max_bin=P["max_bin"], feature_names=feats, feature_types=FT, enable_categorical=bool(CAT)); del X; gc.collect(); m2 = xgb.train(P, dall, ITERS); del dall; gc.collect()
    S = pl.read_ipc("work/cache/test.feather")
    if X2: S = pl.concat([S, pl.read_ipc(f"work/cache/test_{X2}.feather")], how="horizontal")
    ids = S["id"]; ps = np.concatenate([m2.inplace_predict(S[i:i + 200000].select(feats).to_numpy().astype(np.float32)) for i in range(0, len(S), 200000)]) if not CAT else \
          np.concatenate([m2.predict(xgb.DMatrix(ctx(S[i:i + 200000].select([c for c in feats if not c.endswith("_cat")]).to_numpy().astype(np.float32)), feature_names=feats, feature_types=FT, enable_categorical=True)) for i in range(0, len(S), 200000)])
    np.save(f"{out}/test_pred.npy", ps); pl.DataFrame({"id": ids, "watched": ps}).write_csv(f"subs/{name}.csv"); log(f"wrote subs/{name}.csv mean {ps.mean():.4f}")
