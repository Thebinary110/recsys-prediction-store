"""WatchCL decision eval: does adding the Transformer (sup or cl) to Candidate A help on all three folds?
Folds: 27 Oct (train 25-26), 28 Oct (train 25-27), gap (train 25-26 -> 28 Oct). Base A = .4 xgb3(3) + .4 xgb5(3) + .1 lgb3(3) + .1 nn3(8)
rank blend; New = (1 - w) A + w rank(model), the SAME w on every fold. Request bootstrap 300. Segments: post seen / unseen in fold's train days.
(candT itself needs tune15 seed runs not yet finished; A differs from candT only in the xgb3 slot.)"""
import numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); yy = T["watched"].to_numpy()
post = pl.read_parquet("data/train.parquet", columns=["feature18"])["feature18"]
Bl = lambda a, b, l, n: .4 * a + .4 * b + .1 * l + .1 * n
for fold, day, hist in (("27", "2026-10-27", "2026-10-27"), ("28", "2026-10-28", "2026-10-28"), ("gap", "2026-10-28", "2026-10-27")):
    v = d == np.datetime64(day); y = yy[v]
    seen = post.filter(pl.Series(v)).is_in(post.filter(pl.Series(d < np.datetime64(hist))).unique().implode()).to_numpy()
    one = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y); bag = lambda L: np.mean([one(n) for n in L], 0)
    if fold == "gap":
        g = lambda m, k: [f"g_{m}_s{s}" for s in range(k)]; A = Bl(bag(g("xgb3", 3)), bag(g("xgb5", 3)), bag(g("lgb3", 3)), bag(g("nn3", 8))); M = {"wsup": "g_wsup", "wcl": "g_wcl", "wsup5": "g_wsup5"}
    else:
        h3, h5, hl, hn = ("xgb3_f27", "xgb5_27", "lgb3_27", "nn3_27") if fold == "27" else ("xgb3", "xgb5", "lgb3", "nn3")
        A = Bl(bag([h3, f"xgb3_s1_{fold}", f"xgb3_s2_{fold}"]), bag([h5, f"xgb5_s1_{fold}", f"xgb5_s2_{fold}"]), bag([hl, f"lgb3_s1_{fold}", f"lgb3_s2_{fold}"]), bag([hn] + [f"nn3_s{s}_{fold}" for s in range(1, 8)]))
        M = {k: f"{k}_{fold}" for k in ("wsup", "wcl", "wsup5")}
    rq = T["request_id"].filter(pl.Series(v)).cast(pl.Categorical).to_physical().to_numpy(); uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
    rng = np.random.default_rng(0); draws = [np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]) for _ in range(300)]
    AU = lambda p, m=slice(None): roc_auc_score(y[m], p[m])
    print(f"FOLD {fold}: A {AU(A):.5f} (seen {AU(A, seen):.5f}, unseen {AU(A, ~seen):.5f}; unseen-post rows {(~seen).mean():.1%})", flush=True)
    for k, n in M.items():
        try: m = one(n)
        except FileNotFoundError: print(f"  {k}: not run yet"); continue
        line = f"  {k:6s} alone {AU(m):.5f} seen {AU(m, seen):.5f} unseen {AU(m, ~seen):.5f} |"
        for w in (.05, .10, .20):
            p = (1 - w) * A + w * m; x = np.array([AU(p, i) - AU(A, i) for i in draws])
            line += f" {w:.0%}: {AU(p) - AU(A):+.5f} [{np.quantile(x, .025):+.5f},{np.quantile(x, .975):+.5f}] (uns {AU(p, ~seen) - AU(A, ~seen):+.5f})"
        print(line, flush=True)
