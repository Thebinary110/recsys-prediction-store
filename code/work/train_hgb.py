"""ELIGIBLE TRACK: scikit-learn HistGradientBoostingClassifier on the same row features as the xgb members.
Usage: train_hgb.py <name> [full]; env X2, DROP, VALDAY, SKIPDAY, SEED, LR, LEAVES, MSL (min_samples_leaf), L2, MAXF (max_features),
ITERS (max_iter), SOFT + TEACHER (distillation: each training row appears twice, label 1 with weight t and label 0 with weight 1 - t,
t = (1 - SOFT) * y + SOFT * teacher; that is exactly the soft-label log loss).
Early stopping uses an internal 10 % split of the TRAINING rows (validation_fraction), never the validation day."""
import polars as pl, numpy as np, sys, os, time, datetime as dt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; full = len(sys.argv) > 2; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
E = lambda k, d: type(d)(os.environ.get(k, d))
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
X2 = os.environ.get("X2", "x2"); SRC = ["work/cache/train.feather"] + ([f"work/cache/train_{X2}.feather"] if X2 else [])
drop = {"watched", "date", "request_id", "id", "wday"} | set(filter(None, os.environ.get("DROP", "").split(",")))
cols = [(f, c) for f in SRC for c in pl.read_ipc_schema(f) if c not in drop]; feats = [c for _, c in cols]
_h = pl.read_ipc(SRC[0], columns=["date", "watched"]); d = _h["date"].to_numpy(); y = _h["watched"].to_numpy().astype(np.int8); del _h
vd = np.datetime64(os.environ["VALDAY"]) if os.environ.get("VALDAY") else d.max()
tr = d < vd
if os.environ.get("SKIPDAY"): tr &= d != np.datetime64(os.environ["SKIPDAY"])
va = d == vd
X = np.empty((len(y), len(feats)), np.float32)                         # lean load: 100 columns at a time straight into one float32 matrix
for f in SRC:
    js = [j for j, (g, _) in enumerate(cols) if g == f]
    for i in range(0, len(js), 100):
        X[:, js[i:i + 100]] = pl.read_ipc(f, columns=[feats[j] for j in js[i:i + 100]]).to_numpy().astype(np.float32)
SOFT = E("SOFT", 0.0)
P = dict(learning_rate=E("LR", 0.05), max_iter=E("ITERS", 3000), max_leaf_nodes=E("LEAVES", 255), min_samples_leaf=E("MSL", 200), l2_regularization=E("L2", 20.0),
         max_features=E("MAXF", 0.4), max_bins=255, early_stopping=bool(E("ES", 1)), validation_fraction=0.1, n_iter_no_change=E("PATIENCE", 50), scoring="loss", random_state=E("SEED", 0), verbose=0)
log(f"features {len(feats)} | train rows {tr.sum()} val day {vd} rows {va.sum()} | SOFT {SOFT} | {P}")
def fit(idx, params):
    m = HistGradientBoostingClassifier(**params)
    if SOFT:
        t = np.clip((1 - SOFT) * y[idx] + SOFT * np.nan_to_num(np.load(os.environ["TEACHER"])[idx]), 0, 1)
        Xi = np.concatenate([X[idx], X[idx]]); yi = np.r_[np.ones(len(idx), np.int8), np.zeros(len(idx), np.int8)]; wi = np.r_[t, 1 - t]
        m.fit(Xi, yi, sample_weight=wi)
    else:
        m.fit(X[idx], y[idx])
    return m
t0 = time.time(); m = fit(np.where(tr)[0], P)
p = np.concatenate([m.predict_proba(X[np.where(va)[0][i:i + 200000]])[:, 1] for i in range(0, va.sum(), 200000)])
np.save(f"{out}/val_pred.npy", p.astype(np.float32))
log(f"VAL AUC {roc_auc_score(y[va], p):.5f} n_iter {m.n_iter_} fit {time.time() - t0:.0f}s")
if full:
    P2 = dict(P, early_stopping=False, max_iter=int(m.n_iter_ * 1.1)); del m
    m = fit(np.arange(len(y)), P2)
    S = pl.read_ipc("work/cache/test.feather")
    if X2: S = pl.concat([S, pl.read_ipc(f"work/cache/test_{X2}.feather")], how="horizontal")
    ids = S["id"]; ps = np.concatenate([m.predict_proba(S[i:i + 200000].select(feats).to_numpy().astype(np.float32))[:, 1] for i in range(0, len(S), 200000)])
    np.save(f"{out}/test_pred.npy", ps); pl.DataFrame({"id": ids, "watched": ps}).write_csv(f"subs/{name}.csv"); log(f"wrote subs/{name}.csv mean {ps.mean():.4f}")
