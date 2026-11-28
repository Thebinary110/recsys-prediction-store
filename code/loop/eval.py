"""Loop evaluator. usage: loop/eval.py <tag> <hard|dist|add> [--lockbox]
candTB = .5 (rest + .4 T15) + .5 D, D = .4 dX3 + .4 dX5 + .1 dL3 + .1 dN3 (rank-averaged bags, as in work/eval_tb.py).
hard: experiment seeds replace the same seed indices of the T15 bag; dist: of the dX3 bag; add: .9 candTB + .1 exp bag.
env BASEHARD=<tag>: the accepted hard variant replaces tune15 in the baseline before substitution.
28 Oct lockbox rows (loop/lockbox_28.npy) are EXCLUDED by default; --lockbox scores ONLY them (use once, at the end)."""
import sys, os, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
tag, slot = sys.argv[1], sys.argv[2]; LOCK = "--lockbox" in sys.argv; B = 200
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); yy = T["watched"].to_numpy()
post = pl.read_parquet("data/train.parquet", columns=["feature18"])["feature18"]; lb28 = np.load("loop/lockbox_28.npy")
Bl = lambda a, b, l, n: .4 * a + .4 * b + .1 * l + .1 * n
res = {}
for fold, day, hist in (("27", "2026-10-27", "2026-10-27"), ("28", "2026-10-28", "2026-10-28"), ("g", "2026-10-28", "2026-10-27")):
    if LOCK and fold == "27": continue
    v = d == np.datetime64(day); y = yy[v]; one = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y)
    seen = post.filter(pl.Series(v)).is_in(post.filter(pl.Series(d < np.datetime64(hist))).unique().implode()).to_numpy()
    if fold == "g":
        g = lambda m, k=3: [f"g_{m}_s{s}" for s in range(k)]
        L = dict(t15=g("tune15"), x5=g("xgb5"), l3=g("lgb3"), n3=g("nn3", 8), dx3=g("dxgb3"), dx5=g("dxgb5"), dl3=g("dlgb3"), dn3=g("dnn3", 8))
    else:
        f = fold; h5, hl, hn = ("xgb5_27", "lgb3_27", "nn3_27") if f == "27" else ("xgb5", "lgb3", "nn3")
        L = dict(t15=[f"tune15_{f}", f"tune15_s1_{f}", f"tune15_s2_{f}"], x5=[h5, f"xgb5_s1_{f}", f"xgb5_s2_{f}"], l3=[hl, f"lgb3_s1_{f}", f"lgb3_s2_{f}"],
                 n3=[hn] + [f"nn3_s{s}_{f}" for s in range(1, 8)], dx3=[f"fc_s0.75_{f}", f"fc75_s1_{f}", f"fc75_s2_{f}"], dx5=[f"fc_xgb5_{f}", f"fc5_s1_{f}", f"fc5_s2_{f}"],
                 dl3=[f"fc_lgb3_{f}", f"fclgb_s1_{f}", f"fclgb_s2_{f}"], dn3=[f"fc_nn3_{f}"] + [f"fcnn_s{s}_{f}" for s in range(1, 8)])
    if os.environ.get("BASEHARD"): L["t15"] = [f"L_{os.environ['BASEHARD']}_s{s}_{fold}" for s in range(3)]   # accepted hard variant becomes the reference
    R = {k: [one(n) for n in ns] for k, ns in L.items()}; bag = lambda xs: np.mean(xs, 0)
    exp = {s: one(f"L_{tag}_s{s}_{fold}") for s in range(8) if os.path.exists(f"runs/L_{tag}_s{s}_{fold}/val_pred.npy")}
    if not exp: print(f"fold {fold}: no runs"); continue
    def cand(R):
        return .5 * Bl(bag(R["t15"]), bag(R["x5"]), bag(R["l3"]), bag(R["n3"])) + .5 * Bl(bag(R["dx3"]), bag(R["dx5"]), bag(R["dl3"]), bag(R["dn3"]))
    base = cand(R); ref = {"hard": "t15", "dist": "dx3", "x5": "x5", "dx5": "dx5"}.get(slot)
    if ref:
        R2 = dict(R); R2[ref] = [exp.get(s, x) for s, x in enumerate(R[ref])]; new = cand(R2)
    else: new = .9 * base + .1 * bag(list(exp.values()))
    keep = np.ones(len(y), bool)
    if fold != "27": keep = lb28 if LOCK else ~lb28
    yk, bk, nk, sk = y[keep], base[keep], new[keep], seen[keep]
    rq = T["request_id"].filter(pl.Series(v)).filter(pl.Series(keep)).cast(pl.Categorical).to_physical().to_numpy(); uq, inv = np.unique(rq, return_inverse=True)
    rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]; rng = np.random.default_rng(0)
    AU = lambda p, m=slice(None): roc_auc_score(yk[m], p[m]); diff = AU(nk) - AU(bk)
    x = []
    for _ in range(B):
        i = np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]); x.append(AU(nk, i) - AU(bk, i))
    lo, hi = np.quantile(x, [.025, .975]); un = AU(nk, ~sk) - AU(bk, ~sk)
    sa = np.mean([roc_auc_score(y, exp[s]) - roc_auc_score(y, R[ref][s]) for s in exp if ref and s < len(R[ref])]) if ref else float("nan")
    res[fold] = (diff, lo, hi, un)
    print(f"fold {fold:2s} seeds {sorted(exp)} | candTB {AU(bk):.5f} -> {AU(nk):.5f}  diff {diff:+.5f} [{lo:+.5f},{hi:+.5f}]  unseen-post {un:+.5f}  | single-model vs ref (same seeds, all rows) {sa:+.5f}", flush=True)
if len(res) == 3 and not LOCK:
    D = [r[0] for r in res.values()]; ns = len(exp)
    if ns == 1: verdict = "SCREEN PASS" if min(D) > 0 and np.mean(D) >= 5e-5 else "SCREEN FAIL -> REJECT"
    else: verdict = "ACCEPT" if all(r[1] > 0 and r[3] >= -5e-5 for r in res.values()) and min(D) > 0 else "CONFIRM FAIL -> REJECT"
    print(f"mean diff {np.mean(D):+.5f} | VERDICT {verdict}")
