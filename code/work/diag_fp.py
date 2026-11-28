"""First-principles diagnosis on the 28 Oct fold (train 25-27). p = tune15 3-seed mean probability (calibrated, candT's main member); r = candT-structure rank blend.
1) Where are the misordered pairs: within request / within user / across.  2) Oracle level shifts: if we knew the true watch rate of each group
(request, user, post, creator, request size...), how much would AUC rise?  -> tells which LEVEL the error lives at.  3) Is the request-level error
predictable from things a row can see?"""
import numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); v = d == np.datetime64("2026-10-28")
R = pl.read_parquet("data/train.parquet", columns=["request_id", "feature5", "feature18", "feature23", "feature22", "feature13", "feature21"]).filter(pl.Series(v))
y = T["watched"].to_numpy()[v].astype(float); n = len(y)
p = np.mean([np.load(f"runs/{k}/val_pred.npy") for k in ("tune15_28", "tune15_s1_28", "tune15_s2_28")], 0); lg = np.log(p / (1 - p))
one = lambda k: rankdata(np.load(f"runs/{k}/val_pred.npy")) / n; bag = lambda L: np.mean([one(k) for k in L], 0)
r = .4 * bag(["tune15_28", "tune15_s1_28", "tune15_s2_28"]) + .4 * bag(["xgb5", "xgb5_s1_28", "xgb5_s2_28"]) + .1 * bag(["lgb3", "lgb3_s1_28", "lgb3_s2_28"]) + .1 * bag(["nn3"] + [f"nn3_s{s}_28" for s in range(1, 8)])
print(f"28 Oct rows {n}, watch rate {y.mean():.4f}; AUC tune15 bag {roc_auc_score(y, p):.5f}, candT-structure {roc_auc_score(y, r):.5f}")
df = R.with_columns(pl.Series("y", y), pl.Series("p", p), pl.Series("lg", lg))
df = df.with_columns(pl.len().over("request_id").alias("rsize"), pl.col("y").sum().over("request_id").alias("rwatch"), pl.len().over("feature5").alias("usize"))
# 1) pair decomposition
pos, neg = y.sum(), n - y.sum(); tot = pos * neg
def within(key):
    g = df.group_by(key).agg(pl.col("y").sum().alias("a"), pl.len().alias("m")); return float((g["a"] * (g["m"] - g["a"])).sum())
wr, wu = within("request_id"), within("feature5")
def auc_within(key):
    num = den = 0.0
    for (_, sub) in df.select([key, "y", "p"]).group_by(key):
        yy = sub["y"].to_numpy()
        if 0 < yy.sum() < len(yy): a = yy.sum() * (len(yy) - yy.sum()); num += roc_auc_score(yy, sub["p"].to_numpy()) * a; den += a
    return num / den
print(f"\n1) PAIRS: within same request {wr / tot:.2%} of all (pos,neg) pairs, within same user {wu / tot:.2%}; rest are across users.")
print(f"   pair-weighted AUC within request {auc_within('request_id'):.4f}, within user {auc_within('feature5'):.4f}  (global {roc_auc_score(y, p):.4f})")
print(f"   requests: {df['request_id'].n_unique()}, mean size {df['rsize'].mean():.1f}; watches per request by size:")
print(df.group_by(pl.col("rsize").cut([2, 5, 10, 20, 50, 100], left_closed=True).alias("size")).agg(pl.len().alias("rows"), pl.col("y").mean().alias("rate"), pl.col("p").mean().alias("pred"), (pl.col("y").sum() / pl.col("request_id").n_unique()).alias("watch_per_req")).sort("size"))
# 2) oracle level shifts (logit shift so each group's mean prediction matches its truth; smoothed)
def oracle(key, k=5.0):
    g = df.group_by(key).agg(pl.col("y").sum().alias("s"), pl.len().alias("m"), pl.col("p").sum().alias("ps"))
    j = df.select(key).join(g, on=key, how="left"); s, m, ps = j["s"].to_numpy(), j["m"].to_numpy(), j["ps"].to_numpy()
    t = (s + k * ps / m) / (m + k); q = ps / m; t, q = np.clip(t, 1e-4, 1 - 1e-4), np.clip(q, 1e-4, 1 - 1e-4)
    return roc_auc_score(y, lg + np.log(t / (1 - t)) - np.log(q / (1 - q)))
print("\n2) ORACLE: AUC if each group's true watch rate were known (upper bounds, NOT achievable):")
df = df.with_columns([pl.col(c).fill_null("NA") for c in ("feature13", "feature21", "feature22", "feature23", "feature18")])
for key in ("feature13", "feature21"):
    print(f"   {key:11s} {oracle(key):.5f}  (+{oracle(key) - roc_auc_score(y, p):.5f})")
# 3) request size: is it what drives the request-level error?
df = df.with_columns((pl.col("rwatch") - pl.col("p").sum().over("request_id")).alias("req_err"))
q = df.unique("request_id")
print(f"\n3) request-level error (true watches - predicted watches): corr with log size {np.corrcoef(np.log(q['rsize'].to_numpy()), q['req_err'].to_numpy())[0, 1]:+.3f}")
print(f"   AUC of log(request size) alone (higher size -> lower rate): {roc_auc_score(y, -np.log(df['rsize'].to_numpy())):.4f}; corr(row pred, log size) {np.corrcoef(lg, np.log(df['rsize'].to_numpy()))[0, 1]:+.3f}")
print(f"   AUC of p + oracle size shift: {oracle('rsize'):.5f}; xrb4-style cross-row model (non-eligible) public 0.888")
