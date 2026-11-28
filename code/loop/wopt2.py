"""Round 5 #20/#21: candW weights (reference) vs (a) weights refitted on 27 Oct over a larger pool, (b) candW weights with a 6-seed novec bag.
usage: wopt2.py pool|nv6 ; env LOCK=1 scores the 28 Oct lockbox rows only (use once)."""
import sys, os, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
mode = sys.argv[1]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); yy = T["watched"].to_numpy(); lb = np.load("loop/lockbox_28.npy")
WC = dict(t15=.5, x5=0, l3=0, n3=.05, dx3=.2, dx5=.15, dl3=0, dn3=.1)
def members(fold, nseeds=3, swap=""):
    v = d == np.datetime64("2026-10-27" if fold == "27" else "2026-10-28"); n = v.sum()
    R = lambda r: rankdata(np.load(f"runs/{r}/val_pred.npy")) / n; bag = lambda rs: np.mean([R(r) for r in rs], 0)
    if fold == "g":
        g = lambda m, k=3: [f"g_{m}_s{s}" for s in range(k)]
        L = dict(x5=g("xgb5"), l3=g("lgb3"), n3=g("nn3", 8), dx3=g("dxgb3"), dx5=g("dxgb5"), dl3=g("dlgb3"), dn3=g("dnn3", 8), t19=g("tune19"), o15=g("tune15"), x3=g("xgb3"))
    else:
        f = fold; h5, hl, hn, h3 = ("xgb5_27", "lgb3_27", "nn3_27", "xgb3_f27") if f == "27" else ("xgb5", "lgb3", "nn3", "xgb3")
        L = dict(x5=[h5, f"xgb5_s1_{f}", f"xgb5_s2_{f}"], l3=[hl, f"lgb3_s1_{f}", f"lgb3_s2_{f}"], n3=[hn] + [f"nn3_s{s}_{f}" for s in range(1, 8)],
                 dx3=[f"fc_s0.75_{f}", f"fc75_s1_{f}", f"fc75_s2_{f}"], dx5=[f"fc_xgb5_{f}", f"fc5_s1_{f}", f"fc5_s2_{f}"],
                 dl3=[f"fc_lgb3_{f}", f"fclgb_s1_{f}", f"fclgb_s2_{f}"], dn3=[f"fc_nn3_{f}"] + [f"fcnn_s{s}_{f}" for s in range(1, 8)],
                 t19=[f"tune19_{f}", f"tune19_s1_{f}", f"tune19_s2_{f}"], o15=[f"tune15_{f}", f"tune15_s1_{f}", f"tune15_s2_{f}"], x3=[h3, f"xgb3_s1_{f}", f"xgb3_s2_{f}"])
    L["t15"] = [f"L_novec_s{s}_{fold}" for s in range(nseeds)]
    L["ws"] = ["g_wsup", "g_wsup5"] if fold == "g" else [f"wsup_{fold}", f"wsup5_{fold}"]
    for kv in filter(None, swap.split(",")):
        k, t = kv.split("="); L[k] = [f"L_{t}_s{s}_{fold}" for s in range(3) if os.path.exists(f"runs/L_{t}_s{s}_{fold}/val_pred.npy")]   # bag of the seeds that exist
    keep = np.ones(n, bool) if fold == "27" else (lb if os.environ.get("LOCK") else ~lb)
    rq = T["request_id"].filter(pl.Series(v)).cast(pl.Categorical).to_physical().to_numpy()
    return {k: bag(x)[keep] for k, x in L.items()}, yy[v][keep], rq[keep]
def boot(y, rq, a, b, B=200):
    uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]; rng = np.random.default_rng(0); xs = []
    for _ in range(B):
        i = np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]); xs.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    return roc_auc_score(y, b) - roc_auc_score(y, a), *np.quantile(xs, [.025, .975])
K = list(WC) + (os.environ.get("EXTRA", "t19,o15,x3").split(",") if mode == "pool" else [])
w0 = np.array([WC.get(k, 0.0) for k in K])
if mode == "pool":
    M, y, _ = members("27", swap=os.environ.get("SWAP", "")); X = np.stack([M[k] for k in K], 1); auc = lambda w: roc_auc_score(y, X @ w); w = w0.copy(); best = base = auc(w); step = .05
    while True:
        imp = False
        for i in range(len(K)):
            for j in range(len(K)):
                if i == j or w[j] < step - 1e-9: continue
                w2 = w.copy(); w2[i] += step; w2[j] -= step; a = auc(w2)
                if a > best + 1e-5: best, w, imp = a, w2, True
        if not imp: break
    print(f"fit on 27 Oct from candW weights: {base:.5f} -> {best:.5f}; weights " + " ".join(f"{k}={x:.2f}" for k, x in zip(K, w)), flush=True)
res = []
for fold in ("28", "g"):
    if mode == "pool":
        M, y, rq = members(fold, swap=os.environ.get("SWAP", "")); X = np.stack([M[k] for k in K], 1); a, b = X @ w0, X @ w
    elif mode == "swap":
        M3, y, rq = members(fold, int(os.environ.get("NS", 3))); M6, _, _ = members(fold, int(os.environ.get("NS", 3)), os.environ["SWAP"]); a = sum(WC[k] * M3[k] for k in WC); b = sum(WC[k] * M6[k] for k in WC)
    else:
        M3, y, rq = members(fold, 3); M6, _, _ = members(fold, 6); a = sum(WC[k] * M3[k] for k in WC); b = sum(WC[k] * M6[k] for k in WC)
    D, lo, hi = boot(y, rq, a, b); res.append((D, lo))
    print(f"fold {fold}{' LOCKBOX' if os.environ.get('LOCK') else ''}: candW {roc_auc_score(y, a):.5f} -> {roc_auc_score(y, b):.5f} diff {D:+.5f} [{lo:+.5f},{hi:+.5f}]", flush=True)
print("VERDICT", "ACCEPT" if all(r[0] > 0 and r[1] > 0 for r in res) else "REJECT")
