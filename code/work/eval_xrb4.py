"""Two-fold acceptance check for xrb4 (user's criteria, 15:55 Nov 14). For one validation day:
  xrb3  = fixed weights 0.037*xr5 + 0.183*xr7 + 0.601*xr8 + 0.179*rr   (rank-normalised validation predictions)
  xrb4  = 0.7*xrb3 + 0.3*xf                                             (fixed, not tuned per fold)
  clean = the same two blends without xr5 (its stage-1 feature has the validation-day leak), weights renormalised
The re-ranker term is ONE run on both folds (rr1 / rr1_27), so the composition is identical across folds.
Paired bootstrap over requests (rows of one request resampled together), 1000 draws: AUC(xrb4) - AUC(xrb3).
Usage: eval_xrb4.py 2026-10-28 xr5 xr7 xr8 rr1 xf1   |   eval_xrb4.py 2026-10-27 xr5_27 xr7_27 xr8_27 rr1_27 xf_27"""
import sys, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
day, n5, n7, n8, nr, nx = sys.argv[1:7]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); m = T["date"].to_numpy() == np.datetime64(day)
y = T["watched"].to_numpy()[m]; rq = T["request_id"].filter(pl.Series(m)).cast(pl.Categorical).to_physical().to_numpy()
r = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / m.sum()
p5, p7, p8, pr, px = (r(n) for n in (n5, n7, n8, nr, nx))
for n, p in zip((n5, n7, n8, nr, nx), (p5, p7, p8, pr, px)): assert len(p) == len(y), n
x3 = 0.037 * p5 + 0.183 * p7 + 0.601 * p8 + 0.179 * pr; x4 = 0.7 * x3 + 0.3 * px
c3 = (0.183 * p7 + 0.601 * p8 + 0.179 * pr) / 0.963; c4 = 0.7 * c3 + 0.3 * px
uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); starts = np.r_[0, np.cumsum(np.bincount(inv))]
rng = np.random.default_rng(0)
def boot(a, b, B=1000):
    out = np.empty(B)
    for i in range(B):
        g = rng.integers(0, len(uq), len(uq)); idx = np.concatenate([rows[starts[k]:starts[k + 1]] for k in g])
        out[i] = roc_auc_score(y[idx], b[idx]) - roc_auc_score(y[idx], a[idx])
    return out
print(f"{day}: rows {len(y)}, requests {len(uq)}; members {n5} {roc_auc_score(y, p5):.5f} {n7} {roc_auc_score(y, p7):.5f} {n8} {roc_auc_score(y, p8):.5f} {nr} {roc_auc_score(y, pr):.5f} {nx} {roc_auc_score(y, px):.5f}")
for tag, a, b in (("original", x3, x4), ("without xr5", c3, c4)):
    d = boot(a, b); A, Bv = roc_auc_score(y, a), roc_auc_score(y, b)
    print(f"  {tag:12s} xrb3 {A:.5f}  xrb4 {Bv:.5f}  diff {Bv - A:+.5f}  95% CI [{np.quantile(d, 0.025):+.5f}, {np.quantile(d, 0.975):+.5f}]  P(diff > 0) {np.mean(d > 0):.3f}")
