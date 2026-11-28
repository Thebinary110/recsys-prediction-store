"""Stage-1 row score for the NON-ELIGIBLE track: out-of-fold (4 folds, grouped by user) XGBoost prediction from row-only
features (x2) for every train row, mean of the fold models for test. Then within-request / within-user competition
features of that score -> work/cache/{train,test}_x7xr.feather (= x6xr + s1 features)."""
import polars as pl, numpy as np, xgboost as xgb, sys
from sklearn.metrics import roc_auc_score
T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x2.feather")], how="horizontal")
S = pl.concat([pl.read_ipc("work/cache/test.feather"), pl.read_ipc("work/cache/test_x2.feather")], how="horizontal")
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"}; feats = [c for c in T.columns if c not in drop]
y = T["watched"].to_numpy(); fold = (pl.read_parquet("data/train.parquet", columns=["feature5"])["feature5"].hash(seed=7) % 4).to_numpy()
X = T.select(feats).to_numpy().astype(np.float32); Xs = S.select(feats).to_numpy().astype(np.float32)
P = dict(objective="binary:logistic", tree_method="hist", device="cuda", learning_rate=0.04, max_depth=8, min_child_weight=50, subsample=0.8, colsample_bytree=0.3, reg_lambda=20, max_bin=256)
oof = np.zeros(len(y), np.float32); ts = np.zeros(len(Xs), np.float32); ds = xgb.DMatrix(Xs)
for k in range(4):
    m = xgb.train(P, xgb.QuantileDMatrix(X[fold != k], y[fold != k]), 500); oof[fold == k] = m.predict(xgb.DMatrix(X[fold == k])); ts += m.predict(ds) / 4
    print("fold", k, roc_auc_score(y[fold == k], oof[fold == k]), flush=True)
print("OOF AUC", roc_auc_score(y, oof)); np.save("work/cache/s1_oof.npy", oof); np.save("work/cache/s1_test.npy", ts)
def comp(n, s):
    r = pl.read_parquet(f"data/{n}.parquet", columns=["request_id", "feature5"]).with_columns(pl.Series("s", s), pl.Series("l", np.log(s / (1 - s))))
    e = [pl.col("s").alias("s1")]
    for g, tag in (("request_id", "rq"), ("feature5", "us")):
        e += [pl.col("s").rank("average", descending=True).over(g).alias(f"s1_{tag}_rank"), (pl.col("s") / pl.col("s").sum().over(g)).alias(f"s1_{tag}_share"), pl.col("s").sum().over(g).alias(f"s1_{tag}_sum"),
              pl.col("s").max().over(g).alias(f"s1_{tag}_max"), pl.col("s").mean().over(g).alias(f"s1_{tag}_mean"), pl.col("s").std().over(g).alias(f"s1_{tag}_std"), (pl.col("s") - pl.col("s").max().over(g)).alias(f"s1_{tag}_dmax"),
              (pl.col("l").exp() / pl.col("l").exp().sum().over(g)).alias(f"s1_{tag}_oddshare"), (pl.col("l") - pl.col("l").mean().over(g)).alias(f"s1_{tag}_ldev"), (1 - (1 - pl.col("s")).product().over(g)).alias(f"s1_{tag}_pany"),
              (pl.col("s").rank("average", descending=True).over(g) / pl.len().over(g)).alias(f"s1_{tag}_relrank")]
    x = r.select(e).cast(pl.Float32)
    pl.concat([pl.read_ipc(f"work/cache/{n}_x6xr.feather"), x], how="horizontal").write_ipc(f"work/cache/{n}_x7xr.feather"); print(n, x.shape)
comp("train", oof); comp("test", ts)
