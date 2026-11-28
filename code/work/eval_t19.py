"""candT vs candT19 (xgb3 slot = tune15 x3 vs tune19 x3; rest = Candidate A) on 27, 28, gap folds. Request bootstrap 300."""
import numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); yy = T["watched"].to_numpy()
Bl = lambda a, b, l, n: .4 * a + .4 * b + .1 * l + .1 * n
for fold, day in (("27", "2026-10-27"), ("28", "2026-10-28"), ("gap", "2026-10-28")):
    v = d == np.datetime64(day); y = yy[v]; one = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y); bag = lambda L: np.mean([one(n) for n in L], 0)
    if fold == "gap":
        g = lambda m: [f"g_{m}_s{s}" for s in range(3)]; rest = lambda x: Bl(x, bag(g("xgb5")), bag(g("lgb3")), bag([f"g_nn3_s{s}" for s in range(8)])); t15, t19 = bag(g("tune15")), bag(g("tune19"))
    else:
        h5, hl, hn = ("xgb5_27", "lgb3_27", "nn3_27") if fold == "27" else ("xgb5", "lgb3", "nn3")
        rest = lambda x: Bl(x, bag([h5, f"xgb5_s1_{fold}", f"xgb5_s2_{fold}"]), bag([hl, f"lgb3_s1_{fold}", f"lgb3_s2_{fold}"]), bag([hn] + [f"nn3_s{s}_{fold}" for s in range(1, 8)]))
        t15, t19 = bag([f"tune15_{fold}", f"tune15_s1_{fold}", f"tune15_s2_{fold}"]), bag([f"tune19_{fold}", f"tune19_s1_{fold}", f"tune19_s2_{fold}"])
    cT, c19 = rest(t15), rest(t19)
    rq = T["request_id"].filter(pl.Series(v)).cast(pl.Categorical).to_physical().to_numpy(); uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
    rng = np.random.default_rng(0); x = []
    for _ in range(300):
        i = np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]); x.append(roc_auc_score(y[i], c19[i]) - roc_auc_score(y[i], cT[i]))
    a, b = roc_auc_score(y, cT), roc_auc_score(y, c19)
    print(f"{fold}: candT {a:.5f}  candT19 {b:.5f}  diff {b - a:+.5f} [{np.quantile(x, .025):+.5f}, {np.quantile(x, .975):+.5f}]", flush=True)
