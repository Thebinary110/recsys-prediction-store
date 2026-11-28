"""Cold-creator specialist evaluation for one fold.
Usage: eval_cold.py 2026-10-27 xgb3_f27 xgb5_27 lgb3_27 nn3_27 cold_27
bl1 = rank blend 0.4 xgb3 + 0.4 xgb5 + 0.1 lgb3 + 0.1 nn3 (the submitted recipe).
Cold creator = raw feature23 with < 1100 rows on training days before the validation day (same rule as COLD in train_xgb.py).
Rank substitution at weight w: inside the cold group only, order = (1-w)*rank(bl1) + w*rank(specialist); the cold rows then
receive bl1's own cold-group scores in that order. Warm rows and the cold-group score distribution are untouched.
Paired bootstrap over requests (1000 draws) for global AUC(substituted) - AUC(bl1)."""
import sys, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata, spearmanr
day, n3, n5, nl, nn, ns = sys.argv[1:7]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); R = pl.read_parquet("data/train.parquet", columns=["feature23", "feature18"])
d = T["date"].to_numpy(); vd = np.datetime64(day); va, past = d == vd, d < vd; y = T["watched"].to_numpy()[va]
def low(c, cut):
    k = R[c]; cnt = pl.DataFrame({"k": k.filter(pl.Series(past))}).group_by("k").agg(pl.len().alias("n"))
    return pl.DataFrame({"k": k.filter(pl.Series(va))}).join(cnt, on="k", how="left")["n"].fill_null(0).to_numpy() < cut
cold, cpost = low("feature23", 1100), low("feature18", 20)
L = lambda n: np.load(f"runs/{n}/val_pred.npy"); rk = lambda p: rankdata(p) / len(p)
M = {n: L(n) for n in (n3, n5, nl, nn, ns)}
for n, p in M.items(): assert len(p) == len(y), (n, len(p), len(y))
bl1 = 0.4 * rk(M[n3]) + 0.4 * rk(M[n5]) + 0.1 * rk(M[nl]) + 0.1 * rk(M[nn]); sp = M[ns]
def sub(w):
    o = bl1.copy(); b, s = bl1[cold], sp[cold]; key = (1 - w) * rk(b) + w * rk(s)
    o[cold] = np.sort(b)[np.argsort(np.argsort(key, kind="stable"), kind="stable")]; return o
rq = T["request_id"].filter(pl.Series(va)).cast(pl.Categorical).to_physical().to_numpy()
uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
rng = np.random.default_rng(0); draws = [np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]) for _ in range(1000)]
A = lambda p, m=slice(None): roc_auc_score(y[m], p[m])
print(f"{day}: val rows {len(y)}, cold-creator rows {cold.sum()} ({cold.mean():.1%}, positives {int(y[cold].sum())}), cold-post rows {cpost.mean():.1%}")
print(f"  members: " + "  ".join(f"{n} {A(p):.5f}" for n, p in M.items()))
print(f"  bl1            global {A(bl1):.5f}  cold-creator {A(bl1, cold):.5f}  warm {A(bl1, ~cold):.5f}  cold-post {A(bl1, cpost):.5f}")
print(f"  specialist alone on cold rows: cold-creator AUC {A(sp, cold):.5f}  (xgb3 {A(M[n3], cold):.5f});  spearman vs bl1 within cold {spearmanr(sp[cold], bl1[cold])[0]:.4f}")
for w in (0.25, 0.5, 0.75, 1.0):
    o = sub(w); assert np.array_equal(o[~cold], bl1[~cold]) and np.allclose(np.sort(o[cold]), np.sort(bl1[cold]))
    dd = np.array([A(o, i) - A(bl1, i) for i in draws])
    print(f"  w={w:.2f}  global {A(o):.5f} ({A(o) - A(bl1):+.5f}, CI [{np.quantile(dd, .025):+.5f}, {np.quantile(dd, .975):+.5f}], P>0 {np.mean(dd > 0):.3f})  cold-creator {A(o, cold):.5f} ({A(o, cold) - A(bl1, cold):+.5f})  cold-post {A(o, cpost):.5f}  warm unchanged")
