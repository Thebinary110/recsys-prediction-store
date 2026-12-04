"""Serving-cost and freshness measurements for the production part of the report.

Run from the project root, inside a memory cap (needs the feature caches and a GPU for the XGBoost fits):
    python report/bench.py
Writes report/data/bench.json.

1. Freshness: the tuned XGBoost (raw vector dimensions dropped) fitted on four training windows and scored on the same
   28 Oct rows (lockbox excluded), two seeds each.
2. Latency: single-thread CPU time of each model family for batches of 1, 50 and 500 rows, and of the request-time
   similarity features. HistGBM is refitted here (its script kept no model file); the MLP is timed with the architecture
   of work/train_nn.py and random weights, which does not change the cost of a forward pass.
"""
import json, os, time, platform, numpy as np, polars as pl, xgboost as xgb
from sklearn.metrics import roc_auc_score

t00 = time.time()
def log(*a): print(time.strftime("%T"), *a, flush=True)

H = pl.read_ipc("work/cache/train.feather", columns=["date", "watched"]); d = H["date"].to_numpy(); y = H["watched"].to_numpy().astype(np.float32)
lb28 = np.load("loop/lockbox_28.npy")
skip = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"}
SRC = ["work/cache/train.feather", "work/cache/train_x2.feather"]
cols = [(f, c) for f in SRC for c in pl.read_ipc_schema(f) if c not in skip]; feats = [c for _, c in cols]
X = np.empty((len(y), len(feats)), np.float32)
for f in SRC:
    js = [j for j, (g, _) in enumerate(cols) if g == f]
    for i in range(0, len(js), 100): X[:, js[i:i + 100]] = pl.read_ipc(f, columns=[feats[j] for j in js[i:i + 100]]).to_numpy().astype(np.float32)
novec_drop = set(open("loop/novec_drop.txt").read().strip().split(","))
nv = np.array([j for j, c in enumerate(feats) if c not in novec_drop]); nvf = [feats[j] for j in nv]
te = [j for j in nv if feats[j].startswith(("te_", "ten_"))]
G = pl.read_ipc("work/cache/train_x2g.feather", columns=[feats[j] for j in te]).to_numpy().astype(np.float32)   # lookups without 27 Oct labels
log(f"loaded {X.shape}, novec features {len(nv)}, lookup columns {len(te)}")
D = lambda s: np.datetime64(f"2026-10-{s}"); va = d == D(28); keep = va.copy(); keep[va] = ~lb28
P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", learning_rate=0.03, max_depth=8, min_child_weight=200.0, subsample=0.9,
         colsample_bytree=0.4, colsample_bynode=1.0, reg_lambda=20.0, reg_alpha=2.0, gamma=0.0, max_bin=256)
out = {"machine": {"cpu": "Arm Cortex-X925 / Cortex-A725, 20 cores", "threads_used": 1, "platform": platform.platform(), "xgboost": xgb.__version__},
       "features": {"all": len(feats), "novec": len(nv)}, "freshness": {}, "latency": {}}


def fit(tr, seed, gap=False):
    Xt, Xv = X[np.ix_(tr, nv)], X[np.ix_(np.where(va)[0], nv)]
    if gap:
        ti = [list(nv).index(j) for j in te]; Xt[:, ti] = G[tr]; Xv[:, ti] = G[va]
    dtr = xgb.QuantileDMatrix(Xt, y[tr], max_bin=256); dva = xgb.QuantileDMatrix(Xv, y[va], ref=dtr, max_bin=256)
    m = xgb.train(dict(P, seed=seed), dtr, 5000, evals=[(dva, "val")], early_stopping_rounds=200, verbose_eval=False)
    p = m.predict(dva, iteration_range=(0, m.best_iteration + 1)); k = ~lb28
    return m, float(roc_auc_score(y[va][k], p[k])), int(m.best_iteration)


rng = np.random.default_rng(0); n2 = int((d < D(27)).sum()); all3 = np.where(d < D(28))[0]
WIN = {"25-26 Oct (two days, one day old)": (np.where(d < D(27))[0], True),
       "27 Oct only (one day, fresh)": (np.where(d == D(27))[0], False),
       "25-27 Oct, random half": (np.sort(rng.choice(all3, n2, replace=False)), False),
       "25-27 Oct (three days, fresh)": (all3, False)}
model = None
for name, (tr, gap) in WIN.items():
    r = []
    for seed in (0, 1):
        m, a, it = fit(tr, seed, gap); r.append((a, it)); log(name, seed, round(a, 5), it)
        if name.startswith("25-27 Oct (three") and seed == 0: model = m
    out["freshness"][name] = {"train_rows": int(len(tr)), "auc": [a for a, _ in r], "best_iter": [i for _, i in r]}
json.dump(out, open("report/data/bench.json", "w"), indent=1)

# ---------------------------------------------------------------- latency (single thread, CPU)
def timeit(fn, reps):
    fn(); t = []
    for _ in range(reps):
        a = time.perf_counter(); fn(); t.append(time.perf_counter() - a)
    return float(np.median(t) * 1e3)                                           # milliseconds

BATCH = (1, 50, 500); REPS = {1: 300, 50: 60, 500: 15}; vi = np.where(va)[0][:5000]
model.set_param({"device": "cpu", "nthread": 1}); best = model.best_iteration + 1; Xs = np.ascontiguousarray(X[np.ix_(vi, nv)])
out["latency"]["XGBoost (tuned)"] = {"trees": best, "depth": 8, "features": len(nv),
                                       "ms": {b: timeit(lambda b=b: model.inplace_predict(Xs[:b], iteration_range=(0, best)), REPS[b]) for b in BATCH}}
model.save_model("report/data/bench_xgb.ubj"); out["latency"]["XGBoost (tuned)"]["model_mb"] = os.path.getsize("report/data/bench_xgb.ubj") / 1e6; os.remove("report/data/bench_xgb.ubj")
log("xgb", out["latency"]["XGBoost (tuned)"])

import lightgbm as lgb
for lab, run in (("LightGBM", "lgb3"), ("Distilled LightGBM", "d75_lgb3")):
    b = lgb.Booster(model_file=f"runs/{run}/model.txt"); fn = b.feature_name(); sch = [set(pl.read_ipc_schema(f)) for f in SRC]
    L = pl.concat([pl.read_ipc(f, columns=[c for c in fn if c in s], n_rows=5000) for f, s in zip(SRC, sch)], how="horizontal").select(fn).to_numpy().astype(np.float32)
    out["latency"][lab] = {"trees": b.num_trees(), "leaves": 127, "features": len(fn), "model_mb": os.path.getsize(f"runs/{run}/model.txt") / 1e6,
                           "ms": {k: timeit(lambda k=k: b.predict(L[:k], num_threads=1), REPS[k]) for k in BATCH}}
    log(lab, out["latency"][lab])

import torch, torch.nn as nn
torch.set_num_threads(1); meta = json.load(open("work/cache/meta.json"))
cats = [c for c in meta["strs"] if c != "feature5" and 1 < meta["cat_info"][c]["vocab"] <= 5000]; card = [meta["cat_info"][c]["vocab"] + 1 for c in cats]
class Net(nn.Module):
    def __init__(s, dn, card, k=4, W=1024, DO=0.3):
        super().__init__()
        s.emb = nn.ModuleList([nn.Embedding(c, min(32, int(4 * c ** 0.25) + 2)) for c in card]); de = sum(e.embedding_dim for e in s.emb)
        s.bn = nn.BatchNorm1d(dn); s.trunk = nn.Sequential(nn.Linear(dn + de, W), nn.SiLU(), nn.Dropout(DO), nn.Linear(W, W), nn.SiLU(), nn.Dropout(DO), nn.Linear(W, W // 2), nn.SiLU(), nn.Dropout(DO))
        s.heads = nn.Linear(W // 2, k)
    def forward(s, xn, xc):
        return s.heads(s.trunk(torch.cat([s.bn(xn), torch.cat([m(xc[:, i]) for i, m in enumerate(s.emb)], 1)], 1)))
net = Net(1270, card).eval(); xn = torch.randn(500, 1270); xc = torch.stack([torch.randint(0, c, (500,)) for c in card], 1)
with torch.no_grad():
    out["latency"]["MLP"] = {"parameters_m": sum(p.numel() for p in net.parameters()) / 1e6, "features": 1270 + len(card),
                             "ms": {b: timeit(lambda b=b: net(xn[:b], xc[:b]), REPS[b]) for b in BATCH}}
log("mlp", out["latency"]["MLP"])

# request-time features: norms, dot products and cosines of the 14 vectors of a candidate (91 pairs)
V = np.random.default_rng(0).standard_normal((500, 14, 32)).astype(np.float32); iu = np.triu_indices(14, 1)
def sims(b):
    v = V[:b]; g = v @ v.transpose(0, 2, 1); n = np.sqrt(np.einsum("bii->bi", g)); dot = g[:, iu[0], iu[1]]
    return np.concatenate([n, dot, dot / (n[:, iu[0]] * n[:, iu[1]] + 1e-12)], 1)
assert sims(5).shape == (5, 196)
out["latency"]["Vector similarities (196 columns)"] = {"ms": {b: timeit(lambda b=b: sims(b), REPS[b] * 3) for b in BATCH}}
log("sims", out["latency"]["Vector similarities (196 columns)"])
json.dump(out, open("report/data/bench.json", "w"), indent=1)

# HistGBM: refit of the blend member's configuration on 25-27 Oct (same features as the tuned XGBoost), then timed on one thread
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
t0 = time.time()
hm = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=3000, max_leaf_nodes=255, min_samples_leaf=200, l2_regularization=20.0, max_features=0.4, max_bins=255,
                                    early_stopping=True, validation_fraction=0.1, n_iter_no_change=50, scoring="loss", random_state=0).fit(X[np.ix_(all3, nv)], y[all3].astype(np.int8))
ph = hm.predict_proba(X[np.ix_(np.where(keep)[0], nv)])[:, 1]; Xh = Xs
with threadpool_limits(1):
    ms = {b: timeit(lambda b=b: hm.predict_proba(Xh[:b]), max(5, REPS[b] // 3)) for b in BATCH}
out["latency"]["HistGBM"] = {"trees": int(hm.n_iter_), "leaves": 255, "features": len(nv), "fit_s": time.time() - t0, "auc_28": float(roc_auc_score(y[keep], ph)), "ms": ms}
log("hgb", out["latency"]["HistGBM"])
out["seconds"] = time.time() - t00
json.dump(out, open("report/data/bench.json", "w"), indent=1)
log("written report/data/bench.json")
