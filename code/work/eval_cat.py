"""Phase-4 table for the native-categorical ablation (one validation day per call).
Usage: eval_cat.py 2026-10-27 cb_base_27 cb_rep_27 cb_add_27
Segments use training rows strictly before the validation day: low-history creator = feature23 seen < 1100 times,
low-history post = feature18 seen < 20 times (same cut-offs as the 14:20 error analysis).
Paired bootstrap over requests (1000 draws) for AUC(candidate) - AUC(baseline); blend = fixed rank weights 5/10/15/20 %."""
import sys, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
day, nb, *cands = sys.argv[1:]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); R = pl.read_parquet("data/train.parquet", columns=["feature23", "feature18"])
d = T["date"].to_numpy(); vd = np.datetime64(day); va = d == vd; past = d < vd; y = T["watched"].to_numpy()[va]
def hist(c, cut):
    k = R[c]; cnt = k.filter(pl.Series(past)).value_counts(); j = pl.DataFrame({c: k.filter(pl.Series(va))}).join(cnt, on=c, how="left")
    return j["count"].fill_null(0).to_numpy() < cut
seg = {"low-history creator": hist("feature23", 1100), "low-history post": hist("feature18", 20)}
rq = T["request_id"].filter(pl.Series(va)).cast(pl.Categorical).to_physical().to_numpy()
uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
rng = np.random.default_rng(0); draws = [np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]) for _ in range(1000)]
P = {n: np.load(f"runs/{n}/val_pred.npy") for n in [nb] + cands}
for n, p in P.items(): assert len(p) == len(y), n
rk = lambda p: rankdata(p) / len(p)
print(f"{day}: rows {len(y)}, requests {len(uq)}, " + ", ".join(f"{k} {m.mean():.1%} of rows" for k, m in seg.items()))
for n, p in P.items():
    line = f"  {n:12s} AUC {roc_auc_score(y, p):.5f}  " + "  ".join(f"{k} {roc_auc_score(y[m], p[m]):.5f}" for k, m in seg.items())
    if n != nb:
        b = P[nb]; dd = np.array([roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], b[i]) for i in draws])
        line += f"  | diff {roc_auc_score(y, p) - roc_auc_score(y, b):+.5f} CI [{np.quantile(dd, .025):+.5f}, {np.quantile(dd, .975):+.5f}]  spearman vs base {np.corrcoef(rk(p), rk(b))[0, 1]:.4f}"
        line += "  blend " + " ".join(f"{w:.0%}:{roc_auc_score(y, (1 - w) * rk(b) + w * rk(p)) - roc_auc_score(y, b):+.5f}" for w in (.05, .10, .15, .20))
    print(line)
