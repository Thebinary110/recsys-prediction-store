"""Deep data analysis (CPU only). Writes analysis/report.txt."""
import polars as pl, numpy as np, sys
from sklearn.metrics import roc_auc_score
out = open("analysis/report.txt", "w")
def P(*a): s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n")
TR, TE = pl.scan_parquet("data/train.parquet"), pl.scan_parquet("data/test.parquet")
sch = TR.collect_schema(); strs = [c for c, t in sch.items() if t == pl.String and c not in ("request_id",)]
nums = [c for c, t in sch.items() if t in (pl.Float32, pl.Int64, pl.Int8) and c not in ("watched",)]
lists = [c for c, t in sch.items() if isinstance(t, pl.List)]
P("## 1. Time, size, label")
for nm, L in (("train", TR), ("test", TE)):
    d = L.select(pl.col("feature1").dt.date().alias("d"), "request_id", *(["watched"] if nm == "train" else [])).collect()
    g = d.group_by("d").agg(pl.len().alias("rows"), pl.col("request_id").n_unique().alias("requests"), *([pl.col("watched").mean().alias("watch_rate")] if nm == "train" else [])).sort("d")
    P(nm, "\n", g)
    rs = d.group_by("request_id").agg(pl.len().alias("n"))["n"]
    P(f"{nm} request size: mean {rs.mean():.2f} median {rs.median()} p90 {rs.quantile(.9)} max {rs.max()} | share of rows in size-1 requests {(rs == 1).sum() / len(d):.3f}")
T = TR.select("request_id", "watched", "feature5", "feature18", "feature23").collect()
q = T.group_by("request_id").agg(pl.len().alias("n"), pl.col("watched").sum().alias("w"))
P("watches per request by size bucket:\n", q.with_columns(pl.col("n").cut([1, 4, 9, 19, 49]).alias("b")).group_by("b").agg(pl.len().alias("requests"), pl.col("w").mean().alias("watches_per_req"), (pl.col("w") / pl.col("n")).mean().alias("rate")).sort("b"))
P(f"requests with >=1 watch {(q['w'] > 0).mean():.3f}; with >=2 watches {(q['w'] > 1).mean():.3f}")
P("\n## 2. Entities and overlap (raw ids)")
S = TE.select("feature5", "feature18", "feature23").collect()
for c, nm in (("feature5", "user"), ("feature18", "post"), ("feature23", "creator")):
    a, b = set(T[c].drop_nulls().unique()), S[c].drop_nulls()
    seen = b.is_in(list(a)).mean()
    per = T.group_by(c).agg(pl.len().alias("n"), pl.col("watched").mean().alias("r"))
    P(f"{nm:8s} train uniq {len(a):>8d} test uniq {b.n_unique():>8d} | test rows whose {nm} is in train {seen:.3f} | train rows/{nm}: median {per['n'].median()} p99 {per['n'].quantile(.99)} | null train {T[c].null_count()} test {S[c].null_count()}")
    big = per.filter(pl.col("n") >= 20); P(f"         {nm}s with >=20 rows: {len(big)}, sd of their watch rate {big['r'].std():.4f} (global {T['watched'].mean():.4f})")
P("\n## 3. String columns: cardinality, nulls, train/test overlap")
A = TR.select(strs).collect(); B = TE.select(strs).collect()
for c in strs:
    ua = A[c].n_unique(); ov = B[c].is_in(A[c].unique().implode()).mean() if True else 0
    P(f"{c:10s} card train {ua:>8d} test {B[c].n_unique():>8d} null% {A[c].null_count() / len(A):.3f}/{B[c].null_count() / len(B):.3f} test-rows-seen {ov:.3f}")
del A, B
P("\n## 4. Numeric columns: missing, constant, duplicates, univariate AUC (28 Oct sample)")
N = TR.select(["feature1", "watched", *nums]).collect()
mis = N.select([pl.col(c).is_null().mean().alias(c) for c in nums]).row(0)
nun = N.select([pl.col(c).n_unique().alias(c) for c in nums]).row(0)
P(f"numeric cols {len(nums)}; constant {sum(u <= 1 for u in nun)}; binary {sum(u == 2 for u in nun)}; <=10 values {sum(u <= 10 for u in nun)}; with any missing {sum(m > 0 for m in mis)}; >50% missing {sum(m > .5 for m in mis)}")
X = N.select(nums).to_numpy().astype(np.float32); y = N["watched"].to_numpy()
# duplicates / near-duplicates via rounded hash on a sample
rng = np.random.default_rng(0); sid = rng.choice(len(X), 200000, replace=False); Xs = np.nan_to_num(X[sid], nan=-9e9)
h = {}
for j in range(X.shape[1]): h.setdefault(Xs[:, j].tobytes(), []).append(nums[j])
dups = [v for v in h.values() if len(v) > 1]; P(f"exact-duplicate column groups {len(dups)} covering {sum(len(v) for v in dups)} cols; e.g. {dups[:5]}")
C = np.corrcoef(np.nan_to_num(Xs, nan=0).T); np.fill_diagonal(C, 0); C = np.nan_to_num(C)
P(f"column pairs with |corr| > 0.99: {int((np.abs(C) > .99).sum() / 2)}; > 0.95: {int((np.abs(C) > .95).sum() / 2)}")
m28 = (N["feature1"].dt.date() == pl.date(2026, 10, 28)).to_numpy(); X28, y28 = X[m28], y[m28]
auc = []
for j, c in enumerate(nums):
    v = X28[:, j]; ok = ~np.isnan(v)
    if ok.sum() < 1000 or np.unique(v[ok]).size < 2: continue
    a = roc_auc_score(y28[ok], v[ok]); auc.append((abs(a - .5), a, c, 1 - ok.mean()))
auc.sort(reverse=True)
P("top 25 single numeric columns by |AUC-0.5| on 28 Oct (AUC, missing share):")
for _, a, c, mm in auc[:25]: P(f"   {c:12s} AUC {a:.4f} miss {mm:.3f}")
P(f"columns with univariate AUC outside [0.45,0.55]: {sum(x[0] > .05 for x in auc)} of {len(auc)}")
del X, Xs, N
P("\n## 5. Vector columns")
V = TR.select(lists[:14]).head(200000).collect()
for c in lists:
    arr = np.array(V[c].drop_nulls().to_list(), dtype=np.float32) if V[c].null_count() < len(V) else None
    if arr is None or arr.ndim != 2: P(f"{c}: all null / ragged"); continue
    nrm = np.linalg.norm(arr, axis=1)
    P(f"{c}: dim {arr.shape[1]} null {V[c].null_count() / len(V):.3f} norm mean {nrm.mean():.3f} sd {nrm.std():.3f} | distinct vectors in 200k rows {np.unique(arr.round(5), axis=0).shape[0]}")
out.close()
