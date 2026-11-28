"""#38 step 1: covariate-shift weights. Domain classifier d(x) = P(test | row features) on train rows vs test rows (raw + similarity features,
te_/ten_ excluded; features only, no labels), 2-fold out-of-fold for the train rows. w = d / (1 - d) * n_train / n_test, clipped to [1/CLIP, CLIP],
mean-normalised. Writes work/cache/advw_c<CLIP>.npy (train length) for CLIP in 3, 10."""
import polars as pl, numpy as np, xgboost as xgb
from sklearn.metrics import roc_auc_score
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"} | set(open("loop/novec_drop.txt").read().strip().split(","))
A = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x2.feather")], how="horizontal"); feats = [c for c in A.columns if c not in drop and not c.startswith(("te_", "ten_"))]
dd = A["date"].to_numpy(); ha = (A["request_id"].hash(seed=9) % 2).to_numpy(); Xa = A.select(feats).to_numpy().astype(np.float32); del A
B = pl.concat([pl.read_ipc("work/cache/test.feather"), pl.read_ipc("work/cache/test_x2.feather")], how="horizontal"); Xb = B.select(feats).to_numpy().astype(np.float32); del B
hb = np.random.default_rng(0).integers(0, 2, len(Xb)); dsc = np.zeros(len(Xa), np.float64); P = dict(objective="binary:logistic", tree_method="hist", device="cuda", max_depth=6, learning_rate=0.1, colsample_bytree=0.5, min_child_weight=50)
for k in (0, 1):
    X = np.r_[Xa[ha != k], Xb[hb != k]]; l = np.r_[np.zeros((ha != k).sum()), np.ones((hb != k).sum())].astype(np.float32); m = xgb.train(P, xgb.QuantileDMatrix(X, l), 200); del X
    dsc[ha == k] = m.predict(xgb.DMatrix(Xa[ha == k])); pb = m.predict(xgb.DMatrix(Xb[hb == k]))
    print(f"fold {k}: out-of-fold train-vs-test AUC {roc_auc_score(np.r_[np.zeros((ha == k).sum()), np.ones(len(pb))], np.r_[dsc[ha == k], pb]):.4f}", flush=True)
r = np.clip(dsc, 1e-4, 1 - 1e-4); r = r / (1 - r) * len(Xa) / len(Xb)
for day in np.unique(dd): print(f"{day}: mean P(test) {dsc[dd == day].mean():.3f} median ratio {np.median(r[dd == day]):.3f}")
print("ratio quantiles", np.quantile(r, [.01, .1, .25, .5, .75, .9, .99]).round(3))
for C in (3, 10):
    w = np.clip(r, 1 / C, C); w /= w.mean(); np.save(f"work/cache/advw_c{C}.npy", w.astype(np.float32)); print(f"clip {C}: effective sample share {(w.sum() ** 2 / (w ** 2).sum()) / len(w):.3f}; mean weight by day " + " ".join(f"{str(day)[5:]}:{w[dd == day].mean():.2f}" for day in np.unique(dd)))
