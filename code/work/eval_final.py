"""Final comparison table of this round, both folds, every candidate vs bl1 AND vs eb5 (request bootstrap, 300 draws).
3-seed defaults (seeds 0-2) for xgb3 / xgb5 / lgb3; nn3 = all 8 seeds. Fixed weights .4/.4/.1/.1; B = .5 hard + .5 distilled.
'+slow' = the xgb3 slot is the mean of the 3-seed xgb3 bag and the lr 0.01 model (xgb6 / fc6), one extra component, same slot weight."""
import numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); yy = T["watched"].to_numpy()
for day, dd in (("2026-10-27", "27"), ("2026-10-28", "28")):
    va = d == np.datetime64(day); y = yy[va]; f = dd == "27"; one = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y); bag = lambda L: np.mean([one(n) for n in L], 0)
    h3, h5, hl, hn = ("xgb3_f27", "xgb5_27", "lgb3_27", "nn3_27") if f else ("xgb3", "xgb5", "lgb3", "nn3")
    Bl = lambda a, b, l, n: .4 * a + .4 * b + .1 * l + .1 * n
    bl1 = Bl(one(h3), one(h5), one(hl), one(hn)); eb5 = .5 * bl1 + .5 * Bl(one(f"fc_s0.75_{dd}"), one(f"fc_xgb5_{dd}"), one(f"fc_lgb3_{dd}"), one(f"fc_nn3_{dd}"))
    H3 = bag([h3, f"xgb3_s1_{dd}", f"xgb3_s2_{dd}"]); H5 = bag([h5, f"xgb5_s1_{dd}", f"xgb5_s2_{dd}"]); HL = bag([hl, f"lgb3_s1_{dd}", f"lgb3_s2_{dd}"]); HN = bag([hn] + [f"nn3_s{s}_{dd}" for s in range(1, 8)])
    D3 = bag([f"fc_s0.75_{dd}", f"fc75_s1_{dd}", f"fc75_s2_{dd}"]); D5 = bag([f"fc_xgb5_{dd}", f"fc5_s1_{dd}", f"fc5_s2_{dd}"]); DL = bag([f"fc_lgb3_{dd}", f"fclgb_s1_{dd}", f"fclgb_s2_{dd}"]); DN = bag([f"fc_nn3_{dd}"] + [f"fcnn_s{s}_{dd}" for s in range(1, 8)])
    A = Bl(H3, H5, HL, HN); B = .5 * A + .5 * Bl(D3, D5, DL, DN)
    As = Bl(.5 * H3 + .5 * one(f"xgb6_{dd}"), H5, HL, HN); Bs = .5 * As + .5 * Bl(.5 * D3 + .5 * one(f"fc6_{dd}"), D5, DL, DN)
    rq = T["request_id"].filter(pl.Series(va)).cast(pl.Categorical).to_physical().to_numpy(); uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
    rng = np.random.default_rng(0); draws = [np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]) for _ in range(300)]
    AU = lambda p, i=slice(None): roc_auc_score(y[i], p[i])
    def ci(p, r): x = np.array([AU(p, i) - AU(r, i) for i in draws]); return f"{AU(p) - AU(r):+.5f} [{np.quantile(x, .025):+.5f}, {np.quantile(x, .975):+.5f}]"
    print(f"{day}: bl1 {AU(bl1):.5f}  eb5 {AU(eb5):.5f} | single models: xgb3 {AU(one(h3)):.5f}  xgb3 lr0.01 {AU(one(f'xgb6_{dd}')):.5f}  distilled lr0.01 {AU(one(f'fc6_{dd}')):.5f}", flush=True)
    for tag, p in (("A  3-seed all-model, hard", A), ("B  3-seed all-model, hard+distilled", B), ("A+slow", As), ("B+slow", Bs)):
        print(f"  {tag:36s} AUC {AU(p):.5f}  vs bl1 {ci(p, bl1)}  vs eb5 {ci(p, eb5)}", flush=True)
