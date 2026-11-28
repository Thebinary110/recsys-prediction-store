"""#37 step 1: rank row features by train-vs-TEST drift (te_/ten_ excluded), features only, no labels. Writes loop/advdrop_rank.json."""
import polars as pl, numpy as np, xgboost as xgb, json
from sklearn.metrics import roc_auc_score
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"} | set(open("loop/novec_drop.txt").read().strip().split(","))
A = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x2.feather")], how="horizontal"); feats = [c for c in A.columns if c not in drop and not c.startswith(("te_", "ten_"))]
B = pl.concat([pl.read_ipc("work/cache/test.feather"), pl.read_ipc("work/cache/test_x2.feather")], how="horizontal")
rng = np.random.default_rng(0); ia = rng.choice(len(A), 500000, replace=False); ib = rng.choice(len(B), 500000, replace=False)
X = np.r_[A[ia].select(feats).to_numpy().astype(np.float32), B[ib].select(feats).to_numpy().astype(np.float32)]; l = np.r_[np.zeros(500000), np.ones(500000)].astype(np.float32); p = rng.permutation(len(l)); X, l = X[p], l[p]
rank = []; cols = list(range(len(feats)))
for rnd in range(4):                                         # iterative: drop the top drifters, refit, see what remains
    m = xgb.train(dict(objective="binary:logistic", tree_method="hist", device="cuda", max_depth=6, learning_rate=0.1, colsample_bytree=0.5), xgb.QuantileDMatrix(X[:700000][:, cols], l[:700000]), 150)
    auc = roc_auc_score(l[700000:], m.inplace_predict(X[700000:][:, cols])); imp = m.get_score(importance_type="total_gain"); top = [cols[int(k[1:])] for k, _ in sorted(imp.items(), key=lambda kv: -kv[1])[:15]]
    print(f"round {rnd}: train-vs-test AUC {auc:.4f} with {len(cols)} features; top: " + ", ".join(feats[j] for j in top[:10]), flush=True); rank += [feats[j] for j in top]; cols = [c for c in cols if c not in set(top)]
m = xgb.train(dict(objective="binary:logistic", tree_method="hist", device="cuda", max_depth=6, learning_rate=0.1, colsample_bytree=0.5), xgb.QuantileDMatrix(X[:700000][:, cols], l[:700000]), 150)
print(f"after dropping {len(rank)}: AUC {roc_auc_score(l[700000:], m.inplace_predict(X[700000:][:, cols])):.4f}"); json.dump(rank, open("loop/advdrop_rank.json", "w"))
