import polars as pl, numpy as np, datetime as dt
from sklearn.metrics import roc_auc_score
from scipy.sparse.csgraph import connected_components
out = open("analysis/report.txt", "a")
def P(*a): s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n")
TR, TE = pl.scan_parquet("data/train.parquet"), pl.scan_parquet("data/test.parquet")
sch = TR.collect_schema(); nums = [c for c, t in sch.items() if t in (pl.Float32, pl.Int64, pl.Int8) and c != "watched"]
lists = [c for c, t in sch.items() if isinstance(t, pl.List)]
N = TR.select(pl.col("feature1").dt.date().alias("d"), "watched", *nums).collect()
X = N.select(nums).to_numpy().astype(np.float32); y = N["watched"].to_numpy(); d = N["d"].to_numpy(); del N
rng = np.random.default_rng(0); sid = rng.choice(len(X), 200000, replace=False); Xs = np.nan_to_num(X[sid], nan=0)
C = np.corrcoef(Xs.T); np.fill_diagonal(C, 0); C = np.nan_to_num(C)
for th in (.99, .95, .9):
    k, lab = connected_components(np.abs(C) > th, directed=False); sizes = np.bincount(lab)
    P(f"correlation clusters at |r|>{th}: {k} groups from {len(nums)} cols; largest groups {sorted(sizes)[-5:]}; singletons {(sizes == 1).sum()}")
k, lab = connected_components(np.abs(C) > .99, directed=False); big = np.argsort(np.bincount(lab))[-3:]
for b in big: P("  example cluster:", [nums[j] for j in np.where(lab == b)[0]][:12], "...")
m28 = d == np.datetime64("2026-10-28"); X28, y28 = X[m28], y[m28]
auc = []
for j, c in enumerate(nums):
    v = X28[:, j]; ok = ~np.isnan(v)
    if ok.sum() < 1000 or np.unique(v[ok]).size < 2: continue
    a = roc_auc_score(y28[ok], v[ok]); auc.append((abs(a - .5), a, c, 1 - ok.mean()))
auc.sort(reverse=True)
P("top 25 single numeric columns by |AUC-0.5| on 28 Oct:")
for _, a, c, mm in auc[:25]: P(f"   {c:12s} AUC {a:.4f} miss {mm:.3f}")
P(f"univariate AUC outside [0.45,0.55]: {sum(x[0] > .05 for x in auc)} of {len(auc)}; outside [0.40,0.60]: {sum(x[0] > .1 for x in auc)}")
# stability of the univariate signal across days
P("day-to-day stability of top-10 univariate AUCs (25-26 / 27 / 28):")
for _, a, c, _ in auc[:10]:
    j = nums.index(c); r = []
    for days in (["2026-10-25", "2026-10-26"], ["2026-10-27"], ["2026-10-28"]):
        m = np.isin(d, np.array(days, dtype="datetime64[D]")); v = X[m, j]; ok = ~np.isnan(v); r.append(roc_auc_score(y[m][ok], v[ok]))
    P(f"   {c:12s} " + " / ".join(f"{x:.4f}" for x in r))
# missingness as signal
mi = []
for j, c in enumerate(nums):
    n = np.isnan(X28[:, j])
    if 0.01 < n.mean() < .99: mi.append((abs(y28[n].mean() - y28[~n].mean()), c, n.mean(), y28[n].mean(), y28[~n].mean()))
mi.sort(reverse=True); P("missingness that shifts watch rate most (col, miss share, rate|missing, rate|present):")
for x in mi[:8]: P(f"   {x[1]:12s} {x[2]:.3f} {x[3]:.4f} {x[4]:.4f}")
del X, Xs
P("\n## 5. Vector columns (200k rows)")
V = TR.select(lists).head(200000).collect()
for c in lists:
    arr = np.array(V[c].drop_nulls().to_list(), dtype=np.float32)
    nrm = np.linalg.norm(arr, axis=1)
    P(f"{c}: dim {arr.shape[1]} null {V[c].null_count() / len(V):.3f} norm mean {nrm.mean():.3f} sd {nrm.std():.3f} distinct {np.unique(arr.round(5), axis=0).shape[0]}")
out.close()
