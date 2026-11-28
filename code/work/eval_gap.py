"""Candidates on the gap fold (train 25-26 Oct -> 28 Oct), with the one-day fold (train 25-27 -> 28) beside it.
bl1 = seed-0 singles .4/.4/.1/.1; eb5 = .5 bl1 + .5 distilled seed-0 singles; A = seed bags (xgb3 3, xgb5 3, lgb3 3, nn3 8); B = .5 A + .5 distilled bags.
Segments on 28 Oct: posts with / without history in the fold's training days. Request bootstrap (300)."""
import numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); v = d == np.datetime64("2026-10-28"); y = T["watched"].to_numpy()[v]
post = pl.read_parquet("data/train.parquet", columns=["feature18"])["feature18"]
seen = post.filter(pl.Series(v)).is_in(post.filter(pl.Series(d < np.datetime64("2026-10-27"))).unique().implode()).to_numpy()
one = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y); bag = lambda L: np.mean([one(n) for n in L], 0); Bl = lambda a, b, l, n: .4 * a + .4 * b + .1 * l + .1 * n
rq = T["request_id"].filter(pl.Series(v)).cast(pl.Categorical).to_physical().to_numpy(); uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
rng = np.random.default_rng(0); draws = [np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]) for _ in range(300)]
AU = lambda p, m=slice(None): roc_auc_score(y[m], p[m])
def show(tag, C):
    bl1, eb5, A, B = C; print(f"{tag}: post with history {seen.mean():.1%} of rows (gap fold definition)")
    for n, p in (("bl1", bl1), ("eb5", eb5), ("A", A), ("B", B)):
        line = f"  {n:4s} AUC {AU(p):.5f}  post seen {AU(p, seen):.5f}  post unseen {AU(p, ~seen):.5f}"
        if n != "bl1": x = np.array([AU(p, i) - AU(bl1, i) for i in draws]); line += f"  | vs bl1 {AU(p) - AU(bl1):+.5f} [{np.quantile(x, .025):+.5f}, {np.quantile(x, .975):+.5f}]"
        if n == "B": x = np.array([AU(B, i) - AU(A, i) for i in draws]); line += f"  B vs A {AU(B) - AU(A):+.5f} [{np.quantile(x, .025):+.5f}, {np.quantile(x, .975):+.5f}]"
        print(line, flush=True)
g = lambda m, k: [f"g_{m}_s{s}" for s in range(k)]
bl1 = Bl(one("g_xgb3_s0"), one("g_xgb5_s0"), one("g_lgb3_s0"), one("g_nn3_s0")); D0 = Bl(one("g_dxgb3_s0"), one("g_dxgb5_s0"), one("g_dlgb3_s0"), one("g_dnn3_s0"))
A = Bl(bag(g("xgb3", 3)), bag(g("xgb5", 3)), bag(g("lgb3", 3)), bag(g("nn3", 8))); DB = Bl(bag(g("dxgb3", 3)), bag(g("dxgb5", 3)), bag(g("dlgb3", 3)), bag(g("dnn3", 8)))
show("GAP fold (train 25-26 -> 28 Oct)", (bl1, .5 * bl1 + .5 * D0, A, .5 * A + .5 * DB))
b1 = Bl(one("xgb3"), one("xgb5"), one("lgb3"), one("nn3")); e5 = .5 * b1 + .5 * Bl(one("fc_s0.75_28"), one("fc_xgb5_28"), one("fc_lgb3_28"), one("fc_nn3_28"))
A1 = Bl(bag(["xgb3", "xgb3_s1_28", "xgb3_s2_28"]), bag(["xgb5", "xgb5_s1_28", "xgb5_s2_28"]), bag(["lgb3", "lgb3_s1_28", "lgb3_s2_28"]), bag(["nn3"] + [f"nn3_s{s}_28" for s in range(1, 8)]))
B1 = .5 * A1 + .5 * Bl(bag(["fc_s0.75_28", "fc75_s1_28", "fc75_s2_28"]), bag(["fc_xgb5_28", "fc5_s1_28", "fc5_s2_28"]), bag(["fc_lgb3_28", "fclgb_s1_28", "fclgb_s2_28"]), bag(["fc_nn3_28"] + [f"fcnn_s{s}_28" for s in range(1, 8)]))
show("ONE-DAY fold (train 25-27 -> 28 Oct), same segment split", (b1, e5, A1, B1))
