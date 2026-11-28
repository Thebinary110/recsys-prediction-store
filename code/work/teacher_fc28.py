"""Final-refit step of the forward-chained teacher: targets for 28 Oct rows (needed only when students are refit on all four
training days). Same rule as teacher_fc.py: a 28 Oct row in user group k is scored by a teacher fit on days < 28 Oct plus the
other three user groups of 28 Oct. Output: work/cache/teacher_fc_full.npy (all train rows finite). Test file not touched."""
import polars as pl, numpy as np, xgboost as xgb, gc, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open("runs/teacher_fc.log", "a").write(s + "\n")
T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x9xr.feather")], how="horizontal")
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"}; feats = [c for c in T.columns if c not in drop]
y = T["watched"].to_numpy(); d = T["date"].to_numpy(); X = T.select(feats).to_numpy().astype(np.float32); del T; gc.collect()
g = (pl.read_parquet("data/train.parquet", columns=["feature5"])["feature5"].hash(seed=11) % 4).to_numpy()
P = dict(objective="binary:logistic", tree_method="hist", device="cuda", learning_rate=0.03, max_depth=8, min_child_weight=50, subsample=0.8, colsample_bytree=0.3, reg_lambda=20, max_bin=256, seed=0)
tgt = np.load("work/cache/teacher_fc.npy"); D = np.datetime64("2026-10-28"); assert np.isnan(tgt[d == D]).all() and np.isfinite(tgt[d < D]).all()
for k in range(4):
    fit = (d < D) | ((d == D) & (g != k)); idx = np.where((d == D) & (g == k))[0]
    m = xgb.train(P, xgb.QuantileDMatrix(X[fit], y[fit], feature_names=feats), 900); gc.collect()
    tgt[idx] = np.concatenate([m.inplace_predict(X[idx[i:i + 200000]]) for i in range(0, len(idx), 200000)]); del m; gc.collect()
    log(f"target day {D} group {k}: fit rows {fit.sum()}, scored {len(idx)}, AUC {roc_auc_score(y[idx], tgt[idx]):.5f}")
assert np.isfinite(tgt).all(); np.save("work/cache/teacher_fc_full.npy", tgt); log(f"day {D}: teacher target AUC {roc_auc_score(y[d == D], tgt[d == D]):.5f}; teacher_fc_full.npy written")
