"""Input-transformation check (USER: Yeo-Johnson, Box-Cox, squared ...). Trees: any monotone transform leaves the quantile bins, hence the model,
unchanged -> only tested for the NEURAL member (TabM, currently quantile -> normal). Builds alternative numeric caches with the same column layout
as work/cache/nn_x2.npz (train rows only; Sn is a 1-row placeholder, never used here):
  nn_x2yj  Yeo-Johnson (lambda by maximum likelihood per column) + standardise
  nn_x2bc  Box-Cox on strictly positive columns, Yeo-Johnson on the rest, + standardise
  nn_x2log sign(x) * log1p(|x|) + standardise
  nn_x2sq  current quantile-normal inputs + squares of the 60 most-used numeric columns (z^2 - 1)
All fitted on a 300k-row sample of days before 27 Oct (so both folds are clean); NaN -> 0 with the same NaN flags; clipped to [-5, 5]. Also prints skewness."""
import polars as pl, numpy as np, json, warnings
from scipy.stats import skew
from sklearn.preprocessing import PowerTransformer
warnings.filterwarnings("ignore")
meta = json.load(open("work/cache/meta.json")); T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x2.feather")], how="horizontal")
skip = {"watched", "date", "request_id", "id", "wday"} | set(meta["strs"]); nums = [c for c in T.columns if c not in skip]; d = T["date"].to_numpy()
X = T.select(nums).to_numpy().astype(np.float32); del T; X[~np.isfinite(X)] = np.nan; flag = np.where(np.isnan(X).mean(0) > 0.01)[0]; QN = np.load("work/cache/nn_x2.npz")["Xn"]; assert QN.shape[1] == len(nums) + len(flag)
fit = np.random.RandomState(0).choice(np.where(d < np.datetime64("2026-10-27"))[0], 300000, replace=False); Xf = X[fit].astype(np.float64)
sk = np.array([skew(c[np.isfinite(c)]) if np.isfinite(c).sum() > 100 and np.nanstd(c) > 0 else 0.0 for c in Xf.T]); pos = np.nanmin(Xf, 0) > 0
print(f"numeric columns {len(nums)}; |skew| > 2: {(np.abs(sk) > 2).sum()}, > 10: {(np.abs(sk) > 10).sum()}; strictly positive (Box-Cox applicable): {pos.sum()}; median |skew| {np.median(np.abs(sk)):.2f}", flush=True)
def finish(B, tag):
    F = np.isnan(X[:, flag]).astype(np.float32); B = B.astype(np.float32); B[~np.isfinite(B)] = 0; O = np.clip(np.hstack([B, F]), -5, 5); s2 = np.array([skew(c) for c in O[fit][:, :len(nums)].T]); s2 = s2[np.isfinite(s2)]
    np.savez(f"work/cache/nn_{tag}.npz", Xn=O, Sn=np.zeros((1, O.shape[1]), np.float32)); print(f"{tag}: written, median |skew| after transform {np.median(np.abs(s2)):.2f}, share clipped at +-5 {np.mean(np.abs(O[fit][:, :len(nums)]) >= 5):.4f}", flush=True)
def chunked(tr):
    return np.vstack([tr(X[i:i + 200000].astype(np.float64)) for i in range(0, len(X), 200000)])
yj = PowerTransformer(method="yeo-johnson", standardize=True).fit(Xf); finish(chunked(yj.transform), "x2yj"); print("  Yeo-Johnson lambda quantiles 5/50/95 %:", np.quantile(yj.lambdas_, [.05, .5, .95]).round(2), flush=True)
B = chunked(yj.transform)
if pos.sum():
    bc = PowerTransformer(method="box-cox", standardize=True).fit(Xf[:, pos]); Bp = np.vstack([bc.transform(np.where(X[i:i + 200000][:, pos] > 0, X[i:i + 200000][:, pos], np.nan).astype(np.float64)) for i in range(0, len(X), 200000)]); B[:, pos] = Bp
finish(B, "x2bc"); del B
L = np.sign(Xf) * np.log1p(np.abs(Xf)); mu, sd = np.nanmean(L, 0), np.nanstd(L, 0) + 1e-9; finish(chunked(lambda a: (np.sign(a) * np.log1p(np.abs(a)) - mu) / sd), "x2log")
import csv; top = [r["feature"] for r in csv.DictReader(open("analysis/feature_reliability.csv")) if r["feature"] in nums][:60]; j = [nums.index(c) for c in top]
O = np.hstack([QN[:, :len(nums)], QN[:, j] ** 2 - 1, QN[:, len(nums):]]); print("x2sq: quantile-normal + 60 squared columns ->", O.shape[1], "inputs", flush=True); np.savez("work/cache/nn_x2sq.npz", Xn=np.clip(O, -5, 5).astype(np.float32), Sn=np.zeros((1, O.shape[1]), np.float32))
