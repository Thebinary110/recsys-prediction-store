"""Full distilled ensemble vs bl1 on one fold, fixed bl1 weights (0.4 / 0.4 / 0.1 / 0.1), request bootstrap (500 draws).
Usage: eval_distill_full.py <day> <xgb3> <xgb5> <lgb3> <nn3> <d_xgb3> <d_xgb5> <d_lgb3> <d_nn3>"""
import sys, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
day = sys.argv[1]; H = sys.argv[2:6]; Dn = sys.argv[6:10]; W = [0.4, 0.4, 0.1, 0.1]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); R = pl.read_parquet("data/train.parquet", columns=["feature23"])
d = T["date"].to_numpy(); vd = np.datetime64(day); va, past = d == vd, d < vd; y = T["watched"].to_numpy()[va]
cnt = pl.DataFrame({"k": R["feature23"].filter(pl.Series(past))}).group_by("k").agg(pl.len().alias("n"))
cold = pl.DataFrame({"k": R["feature23"].filter(pl.Series(va))}).join(cnt, on="k", how="left")["n"].fill_null(0).to_numpy() < 1100
rq = T["request_id"].filter(pl.Series(va)).cast(pl.Categorical).to_physical().to_numpy()
uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
rng = np.random.default_rng(0); draws = [np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]) for _ in range(500)]
rk = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y); A = lambda p, m=slice(None): roc_auc_score(y[m], p[m])
h = [rk(n) for n in H]; s = [rk(n) for n in Dn]; bl1 = sum(w * p for w, p in zip(W, h))
def rep(tag, p):
    x = np.array([A(p, i) - A(bl1, i) for i in draws])
    print(f"  {tag:34s} AUC {A(p):.5f}  vs bl1 {A(p) - A(bl1):+.5f} [{np.quantile(x, .025):+.5f}, {np.quantile(x, .975):+.5f}]  cold-creator {A(p, cold) - A(bl1, cold):+.5f}")
print(f"{day}: bl1 {A(bl1):.5f} (cold-creator {A(bl1, cold):.5f})")
print("  members hard -> distilled: " + "  ".join(f"{a} {A(x):.5f} -> {A(z):.5f}" for a, x, z in zip(H, h, s)))
for i in range(4): rep(f"swap {H[i]} only", sum(w * (s[j] if j == i else h[j]) for j, w in enumerate(W)))
rep("all four distilled", sum(w * p for w, p in zip(W, s)))
rep("hard + distilled, half weight each", 0.5 * bl1 + 0.5 * sum(w * p for w, p in zip(W, s)))
