"""Recompute the validation metrics of the eligible (row-only) track from the saved fold predictions.

Run from the project root (needs runs/*/val_pred.npy, work/cache/train.feather, data/train.parquet, loop/lockbox_28.npy):
    python report/metrics.py
Writes report/data/metrics.json. report/report.py reads only that file, so the report can be rebuilt without the data.
"""
import json, os, numpy as np, polars as pl
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

B = 300                                   # request-level bootstrap resamples
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"])
d = T["date"].to_numpy(); yy = T["watched"].to_numpy()
post = pl.read_parquet("data/train.parquet", columns=["feature18"])["feature18"]
lb28 = np.load("loop/lockbox_28.npy")

FOLDS = {"27": ("2026-10-27", "2026-10-27"), "28": ("2026-10-28", "2026-10-28"), "gap": ("2026-10-28", "2026-10-27")}
NAMES = {"x3": "XGBoost, base config", "o15": "XGBoost, tuned (all columns)", "t15": "XGBoost, tuned, raw vector dims dropped",
         "x5": "XGBoost, depth 10", "l3": "LightGBM", "n3": "MLP", "hgb": "HistGBM", "ag": "AutoGluon stack",
         "dx3": "Distilled XGBoost", "dx5": "Distilled XGBoost, depth 10", "dl3": "Distilled LightGBM", "dn3": "Distilled MLP"}


def runs(fold):
    if fold == "gap":
        g = lambda m, k=3: [f"g_{m}_s{s}" for s in range(k)]
        L = dict(x3=g("xgb3"), o15=g("tune15"), x5=g("xgb5"), l3=g("lgb3"), n3=g("nn3", 8),
                 dx3=g("dxgb3"), dx5=g("dxgb5"), dl3=g("dlgb3"), dn3=g("dnn3", 8))
        f = "g"
    else:
        f = fold
        h3, h5, hl, hn = ("xgb3_f27", "xgb5_27", "lgb3_27", "nn3_27") if f == "27" else ("xgb3", "xgb5", "lgb3", "nn3")
        L = dict(x3=[h3, f"xgb3_s1_{f}", f"xgb3_s2_{f}"], o15=[f"tune15_{f}", f"tune15_s1_{f}", f"tune15_s2_{f}"],
                 x5=[h5, f"xgb5_s1_{f}", f"xgb5_s2_{f}"], l3=[hl, f"lgb3_s1_{f}", f"lgb3_s2_{f}"],
                 n3=[hn] + [f"nn3_s{s}_{f}" for s in range(1, 8)],
                 dx3=[f"fc_s0.75_{f}", f"fc75_s1_{f}", f"fc75_s2_{f}"], dx5=[f"fc_xgb5_{f}", f"fc5_s1_{f}", f"fc5_s2_{f}"],
                 dl3=[f"fc_lgb3_{f}", f"fclgb_s1_{f}", f"fclgb_s2_{f}"], dn3=[f"fc_nn3_{f}"] + [f"fcnn_s{s}_{f}" for s in range(1, 8)])
    L["t15"] = [f"L_novec_s{s}_{f}" for s in range(3)]
    L["hgb"] = [f"L_hgb_s{s}_{f}" for s in range(3)]
    L["ag"] = [f"L_ag_s0_{f}"]
    return L


def blends(M, S):
    """M = seed bags, S = first-seed single models. All blends are weighted means of within-day ranks, as in the loop."""
    hard = lambda a: .4 * a + .4 * M["x5"] + .1 * M["l3"] + .1 * M["n3"]
    dist = .4 * M["dx3"] + .4 * M["dx5"] + .1 * M["dl3"] + .1 * M["dn3"]
    W = {"candW": dict(t15=.5, n3=.05, dx3=.2, dx5=.15, dn3=.1),
         "candWH": dict(t15=.4, n3=.05, dx3=.15, dx5=.1, dn3=.1, hgb=.2),
         "candWHA": dict(t15=.25, n3=.05, dx3=.15, dx5=.05, dn3=.1, hgb=.2, ag=.2)}
    out = {"bl1": .4 * S["x3"] + .4 * S["x5"] + .1 * S["l3"] + .1 * S["n3"],
           "candA": hard(M["x3"]), "candT": hard(M["o15"]),
           "candTB": .5 * hard(M["o15"]) + .5 * dist, "candTB_novec": .5 * hard(M["t15"]) + .5 * dist}
    for k, w in W.items():
        out[k] = sum(x * M[m] for m, x in w.items())
    wf = W["candWHA"]
    for m in wf:                                             # leave one member out, weights renormalised
        out[f"loo_{m}"] = sum(x * M[k] for k, x in wf.items() if k != m) / (1 - wf[m])
    hw = {k: x for k, x in wf.items() if not k.startswith("d")}
    out["hard_only"] = sum(x * M[k] for k, x in hw.items()) / sum(hw.values())
    return out, wf


class Boot:
    """Paired request-level bootstrap with a weighted AUC (rows of a request are resampled together)."""
    def __init__(self, y, rq, n=B):
        uq, inv = np.unique(rq, return_inverse=True)
        rng = np.random.default_rng(0)
        self.w = [np.bincount(rng.integers(0, len(uq), len(uq)), minlength=len(uq))[inv].astype(np.float64) for _ in range(n)]
        self.y = y.astype(np.float64)

    def aucs(self, p):
        o = np.argsort(p, kind="stable"); ys = self.y[o]; res = []
        for w in self.w:
            ws = w[o]; wp = ws * ys; wn = ws - wp
            res.append(float((wp * (np.cumsum(wn) - wn)).sum() / (wp.sum() * wn.sum())))
        return np.array(res)

    def diff(self, a, b):
        x = self.aucs(b) - self.aucs(a); lo, hi = np.quantile(x, [.025, .975])
        return [float(lo), float(hi)]


out = {"folds": {}, "names": NAMES, "bootstrap": B}
for fold, (day, hist) in FOLDS.items():
    v = d == np.datetime64(day); y = yy[v]; n = int(v.sum())
    def R(r):
        p = np.load(f"runs/{r}/val_pred.npy"); assert len(p) == n and np.isfinite(p).all(), r
        return rankdata(p) / n
    L = runs(fold)
    seeds = {k: [R(r) for r in rs] for k, rs in L.items()}
    M = {k: np.mean(x, 0) for k, x in seeds.items()}; S = {k: x[0] for k, x in seeds.items()}
    Bd, wf = blends(M, S)
    seen = post.filter(pl.Series(v)).is_in(post.filter(pl.Series(d < np.datetime64(hist))).unique().implode()).to_numpy()
    keep = np.ones(n, bool) if fold == "27" else ~lb28
    rq = T["request_id"].filter(pl.Series(v)).cast(pl.Categorical).to_physical().to_numpy()
    A = lambda p, m=keep: float(roc_auc_score(y[m], p[m]))
    F = {"day": day, "train_rows": int((d < np.datetime64(hist)).sum()), "rows": n, "rows_scored": int(keep.sum()),
         "watch_rate": float(y.mean()), "unseen_post_share": float(1 - seen.mean())}
    F["member"] = {k: {"bag": A(M[k]), "seed0": A(S[k]), "seeds": len(seeds[k]),
                       "seed_aucs": [A(x) for x in seeds[k]]} for k in M}
    F["blend"] = {k: A(p) for k, p in Bd.items()}
    F["blend_seen"] = {k: A(Bd[k], keep & seen) for k in ("bl1", "candT", "candWHA")}
    F["blend_unseen"] = {k: A(Bd[k], keep & ~seen) for k in ("bl1", "candT", "candWHA")}
    F["member_unseen"] = {k: A(M[k], keep & ~seen) for k in M}
    if fold != "27":
        F["lockbox"] = {k: A(Bd[k], lb28) for k in ("bl1", "candA", "candT", "candTB", "candTB_novec", "candW", "candWH", "candWHA", "hard_only")}
        F["lockbox_rows"] = int(lb28.sum())
    bt = Boot(y[keep], rq[keep]); fin = Bd["candWHA"][keep]
    chk = bt.aucs(fin); F["candWHA_ci"] = [float(np.quantile(chk, .025)), float(np.quantile(chk, .975))]
    assert abs(float(np.mean(chk)) - F["blend"]["candWHA"]) < 2e-3
    F["vs"] = {}
    for a, b in (("bl1", "candA"), ("candA", "candT"), ("candT", "candTB"), ("candTB", "candTB_novec"), ("candTB_novec", "candW"),
                 ("candW", "candWH"), ("candWH", "candWHA"), ("bl1", "candWHA"), ("candT", "candWHA"), ("hard_only", "candWHA"), ("candT", "hard_only")):
        F["vs"][f"{b}|{a}"] = [F["blend"][b] - F["blend"][a]] + bt.diff(Bd[a][keep], Bd[b][keep])
    F["loo"] = {m: [F["blend"]["candWHA"] - F["blend"][f"loo_{m}"]] + bt.diff(Bd[f"loo_{m}"][keep], fin) for m in wf}
    ks = list(wf); F["corr_order"] = ks
    F["corr"] = [[float(spearmanr(M[a][keep], M[b][keep]).statistic) for b in ks] for a in ks]
    out["folds"][fold] = F; out["weights"] = wf
    print(fold, {k: round(x, 5) for k, x in F["blend"].items() if not k.startswith("loo")}, flush=True)

os.makedirs("report/data", exist_ok=True)
json.dump(out, open("report/data/metrics.json", "w"), indent=1)
print("written report/data/metrics.json")
