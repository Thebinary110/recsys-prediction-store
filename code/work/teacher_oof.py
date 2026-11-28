"""Teacher out-of-fold predictions on TRAIN rows (cross-row model on x10xr, 4 folds grouped by user) -> work/cache/teacher_oof.npy.
Used only as soft training targets for the row-only (eligible) student; the test file is not touched."""
import polars as pl, numpy as np, xgboost as xgb, gc
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x10xr.feather")], how="horizontal")
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"}; feats = [c for c in T.columns if c not in drop]
y = T["watched"].to_numpy(); X = T.select(feats).to_numpy().astype(np.float32); del T; gc.collect()
fold = (pl.read_parquet("data/train.parquet", columns=["feature5"])["feature5"].hash(seed=11) % 4).to_numpy()
P = dict(objective="binary:logistic", tree_method="hist", device="cuda", learning_rate=0.03, max_depth=8, min_child_weight=50, subsample=0.8, colsample_bytree=0.3, reg_lambda=20, max_bin=256)
oof = np.zeros(len(y), np.float32)
for k in range(4):
    d = xgb.QuantileDMatrix(X[fold != k], y[fold != k]); m = xgb.train(P, d, 900); del d; gc.collect()
    idx = np.where(fold == k)[0]; oof[idx] = np.concatenate([m.inplace_predict(X[idx[i:i + 200000]]) for i in range(0, len(idx), 200000)]); del m; gc.collect()
    print("fold", k, roc_auc_score(y[idx], oof[idx]), flush=True); np.save("work/cache/teacher_oof.npy", oof)
print("OOF AUC", roc_auc_score(y, oof))
