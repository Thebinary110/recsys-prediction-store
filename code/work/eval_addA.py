"""Does a new model add to Candidate A? (both folds, fixed weights, request bootstrap 300)
A = .4 xgb3(3 seeds) + .4 xgb5(3) + .1 lgb3(3) + .1 nn3(8), ranks, exactly as submitted (candA). New = (1 - w) * A + w * rank(model).
Usage: eval_addA.py <model name pattern with {dd}> [...]"""
import sys, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); yy = T["watched"].to_numpy()
for day, dd in (("2026-10-27", "27"), ("2026-10-28", "28")):
    va = d == np.datetime64(day); y = yy[va]; f = dd == "27"; one = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y); bag = lambda L: np.mean([one(n) for n in L], 0)
    h3, h5, hl, hn = ("xgb3_f27", "xgb5_27", "lgb3_27", "nn3_27") if f else ("xgb3", "xgb5", "lgb3", "nn3")
    A = .4 * bag([h3, f"xgb3_s1_{dd}", f"xgb3_s2_{dd}"]) + .4 * bag([h5, f"xgb5_s1_{dd}", f"xgb5_s2_{dd}"]) + .1 * bag([hl, f"lgb3_s1_{dd}", f"lgb3_s2_{dd}"]) + .1 * bag([hn] + [f"nn3_s{s}_{dd}" for s in range(1, 8)])
    rq = T["request_id"].filter(pl.Series(va)).cast(pl.Categorical).to_physical().to_numpy(); uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
    rng = np.random.default_rng(0); draws = [np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]) for _ in range(300)]
    AU = lambda p, i=slice(None): roc_auc_score(y[i], p[i]); print(f"{day}: Candidate A {AU(A):.5f}", flush=True)
    for pat in sys.argv[1:]:
        m = one(pat.format(dd=dd)); line = f"  {pat:14s} alone {AU(m):.5f}  spearman vs A {np.corrcoef(m, A)[0, 1]:.4f} |"
        for w in (.05, .10, .15, .20):
            p = (1 - w) * A + w * m; x = np.array([AU(p, i) - AU(A, i) for i in draws]); line += f"  {w:.0%}: {AU(p) - AU(A):+.5f} [{np.quantile(x, .025):+.5f}, {np.quantile(x, .975):+.5f}]"
        print(line, flush=True)
