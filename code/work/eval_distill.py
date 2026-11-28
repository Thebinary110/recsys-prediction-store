"""Forward-chained distillation table for one fold.
Usage: eval_distill.py 2026-10-27 xgb3_f27 xgb5_27 lgb3_27 nn3_27 fc_s0.25_27 fc_s0.5_27 fc_s0.75_27
S0 = bl1; S1 = xgb3 (hard labels); students = xgb3 config with soft targets. For each student: standalone AUC vs S1,
segment AUCs, calibration (mean prediction vs label rate, log loss), and bl1 with the student in xgb3's 0.4 slot vs bl1.
Request-grouped paired bootstrap (500 draws)."""
import sys, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score, log_loss
from scipy.stats import rankdata
day, n3, n5, nl, nn, *studs = sys.argv[1:]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); R = pl.read_parquet("data/train.parquet", columns=["feature23", "feature18"])
d = T["date"].to_numpy(); vd = np.datetime64(day); va, past = d == vd, d < vd; y = T["watched"].to_numpy()[va]
def low(c, cut):
    cnt = pl.DataFrame({"k": R[c].filter(pl.Series(past))}).group_by("k").agg(pl.len().alias("n"))
    return pl.DataFrame({"k": R[c].filter(pl.Series(va))}).join(cnt, on="k", how="left")["n"].fill_null(0).to_numpy() < cut
cold, cpost = low("feature23", 1100), low("feature18", 20)
sim = pl.read_ipc("work/cache/train_x2.feather", columns=["cos_feature30_feature46"])["cos_feature30_feature46"].to_numpy()[va]; sq = np.searchsorted(np.quantile(sim, [.25, .5, .75]), sim)
rq = T["request_id"].filter(pl.Series(va)).cast(pl.Categorical).to_physical().to_numpy()
uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
rng = np.random.default_rng(0); draws = [np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]) for _ in range(500)]
L = {n: np.load(f"runs/{n}/val_pred.npy") for n in [n3, n5, nl, nn] + studs}
for n, p in L.items(): assert len(p) == len(y), n
rk = lambda p: rankdata(p) / len(p); A = lambda p, m=slice(None): roc_auc_score(y[m], p[m])
blend = lambda first: 0.4 * rk(first) + 0.4 * rk(L[n5]) + 0.1 * rk(L[nl]) + 0.1 * rk(L[nn]); bl1 = blend(L[n3])
def boot(a, b): x = np.array([A(b, i) - A(a, i) for i in draws]); return f"{A(b) - A(a):+.5f} [{np.quantile(x, .025):+.5f}, {np.quantile(x, .975):+.5f}]"
seg = lambda p: f"cold-creator {A(p, cold):.5f}  cold-post {A(p, cpost):.5f}  simQ " + " ".join(f"{A(p, sq == k):.4f}" for k in range(4))
print(f"{day}: rows {len(y)}, label rate {y.mean():.4f}")
print(f"  S0 bl1          AUC {A(bl1):.5f}  {seg(bl1)}")
s1 = L[n3]; print(f"  S1 {n3:11s} AUC {A(s1):.5f}  {seg(s1)}  mean pred {s1.mean():.4f}  logloss {log_loss(y, s1):.5f}")
for n in studs:
    p = L[n]; b = blend(p)
    print(f"  {n:14s} AUC {A(p):.5f}  vs S1 {boot(s1, p)}  {seg(p)}  mean pred {p.mean():.4f}  logloss {log_loss(y, p):.5f}  spearman vs S1 {np.corrcoef(rk(p), rk(s1))[0, 1]:.4f}")
    print(f"  {'  bl1 w/ ' + n:14s} AUC {A(b):.5f}  vs bl1 {boot(bl1, b)}  cold-creator {A(b, cold) - A(bl1, cold):+.5f}")
