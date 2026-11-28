"""Adversarial validation (Upstage recipe): how well does each feature alone separate train rows from test rows?
Uses only feature values (no labels, no predictions). Single-feature AUC = |AUC(feature value -> is_test) - 0.5| + 0.5,
NaN treated as its own value. Then one LightGBM on all features for the overall train-vs-test AUC and top drivers.
-> work/cache/adv_auc.json"""
import polars as pl, numpy as np, json, lightgbm as lgb
from sklearn.metrics import roc_auc_score
order = json.load(open("work/cache/gain_order_lgb3.json"))
def load(n):
    a = pl.read_ipc(f"work/cache/{n}.feather"); b = pl.read_ipc(f"work/cache/{n}_x2.feather"); have = set(a.columns)
    return pl.concat([a, b.select([c for c in b.columns if c not in have])], how="horizontal").select(order)
rs = np.random.RandomState(0); A = load("train"); B = load("test")
A = A[rs.choice(len(A), 400000, replace=False)]; B = B[rs.choice(len(B), 400000, replace=False)]
X = np.vstack([A.to_numpy().astype(np.float32), B.to_numpy().astype(np.float32)]); t = np.r_[np.zeros(len(A)), np.ones(len(B))]
auc = {}
for j, c in enumerate(order):
    v = X[:, j].copy(); v[~np.isfinite(v)] = -9e9
    a = roc_auc_score(t, v); auc[c] = float(max(a, 1 - a))
s = sorted(auc.items(), key=lambda kv: -kv[1]); print("single-feature train-vs-test AUC, top 25:", [(c, round(a, 3)) for c, a in s[:25]], flush=True)
print("count >= 0.75:", sum(a >= 0.75 for a in auc.values()), ">= 0.65:", sum(a >= 0.65 for a in auc.values()), ">= 0.6:", sum(a >= 0.6 for a in auc.values()))
idx = rs.permutation(len(t)); tr, te = idx[:600000], idx[600000:]
m = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=63, colsample_bytree=0.3, verbose=-1, num_threads=16), lgb.Dataset(X[tr], t[tr]), 200)
print("all-feature train-vs-test AUC", round(roc_auc_score(t[te], m.predict(X[te])), 4)); g = m.feature_importance("gain"); top = np.argsort(-g)[:15]
print("top drivers:", [(order[i], int(g[i])) for i in top]); json.dump(auc, open("work/cache/adv_auc.json", "w"))
