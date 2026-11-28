"""usage: xeval.py <tag> <slot xr8|xr7|xf> [--lockbox]. xrb4 = .7(.037 xr5 + .183 xr7 + .601 xr8 + .179 rr1) + .3 xf (rank-normalised, as submitted).
The slot member is replaced by the rank-mean of runs/XR_<tag>_s*_<fold>. env BASE8/BASE7=<tag>: accepted variant becomes the reference.
28 Oct lockbox rows (loop/lockbox_28.npy) excluded unless --lockbox (then only those). Request bootstrap B=300."""
import sys, os, glob, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
tag, slot = sys.argv[1], sys.argv[2]; LOCK = "--lockbox" in sys.argv
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); yy = T["watched"].to_numpy(); lb = np.load("loop/lockbox_28.npy")
res = []
for f in ("27", "28"):
    if LOCK and f == "27": continue
    v = d == np.datetime64(f"2026-10-{f}"); y = yy[v]; R = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y)
    bagof = lambda t: np.mean([R(os.path.basename(p)) for p in sorted(glob.glob(f"runs/XR_{t}_s*_{f}")) if os.path.exists(p + "/val_pred.npy")], 0)
    sfx = "_27" if f == "27" else ""
    M = dict(xr5=R("xr5" + sfx), xr7=R("xr7" + sfx), xr8=R("xr8" + sfx), rr=R("rr1" + sfx), xf=R("xf_27" if f == "27" else "xf1"))
    if os.environ.get("BASE8"): M["xr8"] = bagof(os.environ["BASE8"])
    if os.environ.get("BASE7"): M["xr7"] = bagof(os.environ["BASE7"])
    ns = len(glob.glob(f"runs/XR_{tag}_s*_{f}/val_pred.npy"))
    if not ns: print(f"fold {f}: no runs"); continue
    M2 = dict(M); M2[slot] = bagof(tag)
    bl = lambda m: .7 * (.037 * m["xr5"] + .183 * m["xr7"] + .601 * m["xr8"] + .179 * m["rr"]) + .3 * m["xf"]
    a, b = bl(M), bl(M2); k = np.ones(len(y), bool)
    if f == "28": k = lb if LOCK else ~lb
    y_, a, b = y[k], a[k], b[k]
    rq = T["request_id"].filter(pl.Series(v)).filter(pl.Series(k)).cast(pl.Categorical).to_physical().to_numpy(); uq, inv = np.unique(rq, return_inverse=True)
    rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]; rng = np.random.default_rng(0); x = []
    for _ in range(300):
        i = np.concatenate([rows[st[j]:st[j + 1]] for j in rng.integers(0, len(uq), len(uq))]); x.append(roc_auc_score(y_[i], b[i]) - roc_auc_score(y_[i], a[i]))
    D = roc_auc_score(y_, b) - roc_auc_score(y_, a); lo, hi = np.quantile(x, [.025, .975])
    single = roc_auc_score(y, M2[slot]) - roc_auc_score(y, M[slot]); res.append((D, lo))
    print(f"fold {f} seeds {ns} | xrb4 {roc_auc_score(y_, a):.5f} -> {roc_auc_score(y_, b):.5f} diff {D:+.5f} [{lo:+.5f},{hi:+.5f}] | slot {slot} single {roc_auc_score(y, M[slot]):.5f} -> {roc_auc_score(y, M2[slot]):.5f} ({single:+.5f})", flush=True)
if len(res) == 2 and not LOCK:
    ok = all(r[0] > 0 and r[1] > 0 for r in res) and np.mean([r[0] for r in res]) >= 5e-5
    print(f"mean {np.mean([r[0] for r in res]):+.5f} | VERDICT {'ACCEPT' if ok else 'REJECT'}")
