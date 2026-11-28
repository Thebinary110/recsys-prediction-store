"""Candidates A and B on one fold (fixed bl1 weights 0.4 xgb3 / 0.4 xgb5 / 0.1 lgb3 / 0.1 nn3; ranks).
A (hard labels only) = xgb3 slot = mean of 6 seeds, xgb5 slot = mean of 3 seeds, original lgb3 + nn3.
B = 0.5 * A + 0.5 * (same structure with the distilled runs).
Reports: plateau curve (all seed subsets of size k for the xgb3 slot: mean / min / max of the blend AUC), seed sensitivity
(A and B rebuilt from disjoint xgb3 seed sets {0,1,2} and {3,4,5}), segments, spearman vs bl1, request bootstrap (500).
Usage: eval_ab.py <day> <dd>"""
import sys, itertools, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
day, dd = sys.argv[1:3]; f27 = dd == "27"
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); R = pl.read_parquet("data/train.parquet", columns=["feature23", "feature18"])
d = T["date"].to_numpy(); vd = np.datetime64(day); va, past = d == vd, d < vd; y = T["watched"].to_numpy()[va]
def low(c, cut):
    cnt = pl.DataFrame({"k": R[c].filter(pl.Series(past))}).group_by("k").agg(pl.len().alias("n"))
    return pl.DataFrame({"k": R[c].filter(pl.Series(va))}).join(cnt, on="k", how="left")["n"].fill_null(0).to_numpy() < cut
cold, cpost = low("feature23", 1100), low("feature18", 20)
rk = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y); A_ = lambda p, m=slice(None): roc_auc_score(y[m], p[m])
h3 = [rk("xgb3_f27" if f27 else "xgb3")] + [rk(f"xgb3_s{s}_{dd}") for s in range(1, 6)]; h5 = [rk("xgb5_27" if f27 else "xgb5")] + [rk(f"xgb5_s{s}_{dd}") for s in (1, 2)]
d3 = [rk(f"fc_s0.75_{dd}")] + [rk(f"fc75_s{s}_{dd}") for s in range(1, 6)]; d5 = [rk(f"fc_xgb5_{dd}")] + [rk(f"fc5_s{s}_{dd}") for s in (1, 2)]
hl, hn = (rk("lgb3_27"), rk("nn3_27")) if f27 else (rk("lgb3"), rk("nn3")); dl, dn = rk(f"fc_lgb3_{dd}"), rk(f"fc_nn3_{dd}")
Bl = lambda x3, x5, l, n: 0.4 * x3 + 0.4 * x5 + 0.1 * l + 0.1 * n; M = lambda L, idx=None: np.mean(L if idx is None else [L[i] for i in idx], 0)
bl1 = Bl(h3[0], h5[0], hl, hn); eb5 = 0.5 * bl1 + 0.5 * Bl(d3[0], d5[0], dl, dn)
candA = lambda i3=None, i5=None: Bl(M(h3, i3), M(h5, i5), hl, hn); candB = lambda i3=None, i5=None: 0.5 * candA(i3, i5) + 0.5 * Bl(M(d3, i3), M(d5, i5), dl, dn)
Af, Bf = candA(), candB()
rq = T["request_id"].filter(pl.Series(va)).cast(pl.Categorical).to_physical().to_numpy(); uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
rng = np.random.default_rng(0); draws = [np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]) for _ in range(500)]
def row(tag, p, ref=None):
    t = f"  {tag:28s} AUC {A_(p):.5f}  cold-creator {A_(p, cold):.5f}  cold-post {A_(p, cpost):.5f}  spearman vs bl1 {np.corrcoef(p, bl1)[0, 1]:.4f}"
    if ref is not None: x = np.array([A_(p, i) - A_(ref, i) for i in draws]); t += f"  | vs bl1 {A_(p) - A_(ref):+.5f} [{np.quantile(x, .025):+.5f}, {np.quantile(x, .975):+.5f}]"
    print(t)
print(f"{day}"); row("bl1", bl1); row("eb5 (submitted recipe)", eb5, bl1); row("A hard, multi-seed", Af, bl1); row("B hard + distilled, multi-seed", Bf, bl1)
x = np.array([A_(Bf, i) - A_(Af, i) for i in draws]); print(f"  B vs A {A_(Bf) - A_(Af):+.5f} [{np.quantile(x, .025):+.5f}, {np.quantile(x, .975):+.5f}]")
print("  plateau (xgb3 slot = k seeds, xgb5 slot = 1 seed, hard only): " + "  ".join(
    (lambda v: f"k={k} mean {np.mean(v):.5f} [{min(v):.5f}, {max(v):.5f}]")([A_(Bl(M(h3, c), h5[0], hl, hn)) for c in itertools.combinations(range(6), k)]) for k in range(1, 7)))
print("  single hard xgb3 seeds: " + " ".join(f"{A_(p):.5f}" for p in h3) + " | distilled: " + " ".join(f"{A_(p):.5f}" for p in d3))
print("  single hard xgb5 seeds: " + " ".join(f"{A_(p):.5f}" for p in h5) + " | distilled: " + " ".join(f"{A_(p):.5f}" for p in d5))
for s3 in ((0, 1, 2), (3, 4, 5)): print(f"  seed sensitivity, xgb3 seeds {s3}, xgb5 3 seeds: A {A_(candA(s3)):.5f} ({A_(candA(s3)) - A_(bl1):+.5f})  B {A_(candB(s3)):.5f} ({A_(candB(s3)) - A_(bl1):+.5f})")
