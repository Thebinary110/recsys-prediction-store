"""Seed-averaging check on one fold. eb5-style blend = 0.5 * B(hard) + 0.5 * B(distilled), B = 0.4 xgb3 + 0.4 xgb5 + 0.1 lgb3 + 0.1 nn3 (ranks).
Variant: the xgb3 slot (hard and distilled) is the rank-average of 3 seeds instead of 1. Request bootstrap, 500 draws.
Usage: eval_seeds.py <day> <dd>"""
import sys, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
day, dd = sys.argv[1:3]; f27 = dd == "27"
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); va = T["date"].to_numpy() == np.datetime64(day); y = T["watched"].to_numpy()[va]
rk = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y); A = lambda p, i=slice(None): roc_auc_score(y[i], p[i])
h3 = "xgb3_f27" if f27 else "xgb3"; H = [h3] + ([f"xgb5_27", "lgb3_27", "nn3_27"] if f27 else ["xgb5", "lgb3", "nn3"]); Dn = [f"fc_s0.75_{dd}", f"fc_xgb5_{dd}", f"fc_lgb3_{dd}", f"fc_nn3_{dd}"]
B = lambda first, rest: 0.4 * first + 0.4 * rk(rest[0]) + 0.1 * rk(rest[1]) + 0.1 * rk(rest[2])
hs = [rk(h3), rk(f"xgb3_s1_{dd}"), rk(f"xgb3_s2_{dd}")]; ds = [rk(Dn[0]), rk(f"fc75_s1_{dd}"), rk(f"fc75_s2_{dd}")]
bl1 = B(hs[0], H[1:]); eb5 = 0.5 * bl1 + 0.5 * B(ds[0], Dn[1:]); bl1s = B(np.mean(hs, 0), H[1:]); eb5s = 0.5 * bl1s + 0.5 * B(np.mean(ds, 0), Dn[1:])
rq = T["request_id"].filter(pl.Series(va)).cast(pl.Categorical).to_physical().to_numpy(); uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
rng = np.random.default_rng(0); draws = [np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]) for _ in range(500)]
def cmp(tag, a, b): x = np.array([A(b, i) - A(a, i) for i in draws]); print(f"  {tag:44s} {A(a):.5f} -> {A(b):.5f}  {A(b) - A(a):+.5f} [{np.quantile(x, .025):+.5f}, {np.quantile(x, .975):+.5f}]")
print(day, "| xgb3 hard seeds", " ".join(f"{A(p):.5f}" for p in hs), "avg", f"{A(np.mean(hs, 0)):.5f}", "| distilled seeds", " ".join(f"{A(p):.5f}" for p in ds), "avg", f"{A(np.mean(ds, 0)):.5f}")
cmp("bl1: xgb3 slot 1 seed -> 3 seeds", bl1, bl1s); cmp("eb5: xgb3 slots 1 seed -> 3 seeds", eb5, eb5s); cmp("eb5 (3-seed xgb3 slots) vs bl1", bl1, eb5s)
