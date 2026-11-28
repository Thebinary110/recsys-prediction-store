"""candT vs candTB = .5 candT + .5 distilled bags (xgb3 3, xgb5 3, lgb3 3, nn3 8; SOFT .75 forward-chained teacher), and candT19 variants,
on 27, 28, gap folds; overall + post seen / unseen; request bootstrap 300."""
import numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); yy = T["watched"].to_numpy()
post = pl.read_parquet("data/train.parquet", columns=["feature18"])["feature18"]; Bl = lambda a, b, l, n: .4 * a + .4 * b + .1 * l + .1 * n
for fold, day, hist in (("27", "2026-10-27", "2026-10-27"), ("28", "2026-10-28", "2026-10-28"), ("gap", "2026-10-28", "2026-10-27")):
    v = d == np.datetime64(day); y = yy[v]; one = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y); bag = lambda L: np.mean([one(n) for n in L], 0)
    seen = post.filter(pl.Series(v)).is_in(post.filter(pl.Series(d < np.datetime64(hist))).unique().implode()).to_numpy()
    if fold == "gap":
        g = lambda m, k=3: [f"g_{m}_s{s}" for s in range(k)]
        rest = Bl(0, bag(g("xgb5")), bag(g("lgb3")), bag(g("nn3", 8))); t15, t19 = bag(g("tune15")), bag(g("tune19"))
        D = Bl(bag(g("dxgb3")), bag(g("dxgb5")), bag(g("dlgb3")), bag(g("dnn3", 8)))
    else:
        f = fold; h5, hl, hn = ("xgb5_27", "lgb3_27", "nn3_27") if f == "27" else ("xgb5", "lgb3", "nn3")
        rest = Bl(0, bag([h5, f"xgb5_s1_{f}", f"xgb5_s2_{f}"]), bag([hl, f"lgb3_s1_{f}", f"lgb3_s2_{f}"]), bag([hn] + [f"nn3_s{s}_{f}" for s in range(1, 8)]))
        t15, t19 = bag([f"tune15_{f}", f"tune15_s1_{f}", f"tune15_s2_{f}"]), bag([f"tune19_{f}", f"tune19_s1_{f}", f"tune19_s2_{f}"])
        D = Bl(bag([f"fc_s0.75_{f}", f"fc75_s1_{f}", f"fc75_s2_{f}"]), bag([f"fc_xgb5_{f}", f"fc5_s1_{f}", f"fc5_s2_{f}"]), bag([f"fc_lgb3_{f}", f"fclgb_s1_{f}", f"fclgb_s2_{f}"]), bag([f"fc_nn3_{f}"] + [f"fcnn_s{s}_{f}" for s in range(1, 8)]))
    cT = rest + .4 * t15; c19 = rest + .4 * t19; C = {"candT": cT, "candTB (.5 candT + .5 D)": .5 * cT + .5 * D, "candT19B": .5 * c19 + .5 * D, "distilled only D": D}
    rq = T["request_id"].filter(pl.Series(v)).cast(pl.Categorical).to_physical().to_numpy(); uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
    rng = np.random.default_rng(0); draws = [np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]) for _ in range(300)]
    AU = lambda p, m=slice(None): roc_auc_score(y[m], p[m]); print(f"FOLD {fold}", flush=True)
    for n, p in C.items():
        line = f"  {n:26s} {AU(p):.5f}  seen {AU(p, seen):.5f}  unseen {AU(p, ~seen):.5f}"
        if n != "candT": x = np.array([AU(p, i) - AU(cT, i) for i in draws]); line += f"  vs candT {AU(p) - AU(cT):+.5f} [{np.quantile(x, .025):+.5f}, {np.quantile(x, .975):+.5f}] (unseen {AU(p, ~seen) - AU(cT, ~seen):+.5f})"
        print(line, flush=True)
