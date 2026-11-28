"""usage: xadd.py <tag> : xrb5 blend (xeval formula, xr8 slot = 3-seed bag XR_x8) vs (1-w) * rank(xrb5 blend) + w * rank-mean(runs/XR_<tag>_s*_<fold>), w in .05/.1/.2.
28 Oct lockbox rows excluded. Request bootstrap B=300."""
import sys, os, glob, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
tag = sys.argv[1]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); yy = T["watched"].to_numpy(); lb = np.load("loop/lockbox_28.npy")
for f in ("27", "28"):
    v = d == np.datetime64(f"2026-10-{f}"); y = yy[v]; R = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y)
    bagof = lambda t: np.mean([R(os.path.basename(os.path.dirname(p))) for p in sorted(glob.glob(f"runs/XR_{t}_s*_{f}/val_pred.npy"))], 0)
    sfx = "_27" if f == "27" else ""
    a = .7 * (.037 * R("xr5" + sfx) + .183 * R("xr7" + sfx) + .601 * bagof("x8") + .179 * R("rr1" + sfx)) + .3 * R("xf_27" if f == "27" else "xf1")
    n = bagof(tag); k = np.ones(len(y), bool) if f == "27" else ~lb; a = rankdata(a) / len(a)
    rq = T["request_id"].filter(pl.Series(v)).filter(pl.Series(k)).cast(pl.Categorical).to_physical().to_numpy(); uq, inv = np.unique(rq, return_inverse=True)
    rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]; y_ = y[k]
    print(f"fold {f}: xrb5 {roc_auc_score(y_, a[k]):.5f} | {tag} alone {roc_auc_score(y_, n[k]):.5f} ({len(glob.glob(f'runs/XR_{tag}_s*_{f}/val_pred.npy'))} seeds)", flush=True)
    for w in (.05, .1, .2):
        b = (1 - w) * a + w * n; rng = np.random.default_rng(0); x = []
        for _ in range(300):
            i = np.concatenate([rows[st[j]:st[j + 1]] for j in rng.integers(0, len(uq), len(uq))]); x.append(roc_auc_score(y_[i], b[k][i]) - roc_auc_score(y_[i], a[k][i]))
        lo, hi = np.quantile(x, [.025, .975]); print(f"  w {w}: diff {roc_auc_score(y_, b[k]) - roc_auc_score(y_, a[k]):+.5f} [{lo:+.5f},{hi:+.5f}]", flush=True)
