"""Round 4 #19 / xr #7: blend weights fitted on 27 Oct (coordinate moves of .05 between members, from the current weights),
then scored on 28 Oct (lockbox excluded) [+ gap fold for the eligible track] against the fixed weights. usage: wopt.py elig|xr"""
import sys, glob, os, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
mode = sys.argv[1]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); yy = T["watched"].to_numpy(); lb = np.load("loop/lockbox_28.npy")
def members(fold):
    day = "2026-10-27" if fold == "27" else "2026-10-28"; v = d == np.datetime64(day); n = v.sum()
    R = lambda r: rankdata(np.load(f"runs/{r}/val_pred.npy")) / n; bag = lambda rs: np.mean([R(r) for r in rs], 0)
    if mode == "xr":
        sfx = "_27" if fold == "27" else ""
        M = dict(xr5=R("xr5" + sfx), xr7=R("xr7" + sfx), xr8=bag([f"XR_x8_s{s}_{fold}" for s in range(3)]), rr=R("rr1" + sfx), xf=R("xf_27" if fold == "27" else "xf1"))
        w0 = dict(xr5=.7 * .037, xr7=.7 * .183, xr8=.7 * .601, rr=.7 * .179, xf=.3)
    else:
        if fold == "g":
            g = lambda m, k=3: [f"g_{m}_s{s}" for s in range(k)]
            L = dict(x5=g("xgb5"), l3=g("lgb3"), n3=g("nn3", 8), dx3=g("dxgb3"), dx5=g("dxgb5"), dl3=g("dlgb3"), dn3=g("dnn3", 8))
        else:
            f = fold; h5, hl, hn = ("xgb5_27", "lgb3_27", "nn3_27") if f == "27" else ("xgb5", "lgb3", "nn3")
            L = dict(x5=[h5, f"xgb5_s1_{f}", f"xgb5_s2_{f}"], l3=[hl, f"lgb3_s1_{f}", f"lgb3_s2_{f}"], n3=[hn] + [f"nn3_s{s}_{f}" for s in range(1, 8)],
                     dx3=[f"fc_s0.75_{f}", f"fc75_s1_{f}", f"fc75_s2_{f}"], dx5=[f"fc_xgb5_{f}", f"fc5_s1_{f}", f"fc5_s2_{f}"],
                     dl3=[f"fc_lgb3_{f}", f"fclgb_s1_{f}", f"fclgb_s2_{f}"], dn3=[f"fc_nn3_{f}"] + [f"fcnn_s{s}_{f}" for s in range(1, 8)])
        L["t15"] = [f"L_novec_s{s}_{fold}" for s in range(3)]
        M = {k: bag(v) for k, v in L.items()}
        w0 = dict(t15=.2, x5=.2, l3=.05, n3=.05, dx3=.2, dx5=.2, dl3=.05, dn3=.05)
    keep = np.ones(n, bool) if fold == "27" else (lb if os.environ.get("LOCK") else ~lb)
    rq = T["request_id"].filter(pl.Series(v)).cast(pl.Categorical).to_physical().to_numpy()
    return {k: x[keep] for k, x in M.items()}, w0, yy[v][keep], rq[keep]
M, w0, y, _ = members("27"); K = list(w0)
X = np.stack([M[k] for k in K], 1); auc = lambda w: roc_auc_score(y, X @ w)
w = np.array([w0[k] for k in K]); best = auc(w); base27 = best; step = .05
while True:
    imp = False
    for i in range(len(K)):
        for j in range(len(K)):
            if i == j or w[j] < step - 1e-9: continue
            w2 = w.copy(); w2[i] += step; w2[j] -= step; a = auc(w2)
            if a > best + 1e-5: best, w, imp = a, w2, True
    if not imp: break
print(f"fit on 27 Oct: {base27:.5f} -> {best:.5f}; weights " + " ".join(f"{k}={x:.3f}" for k, x in zip(K, w)), flush=True)
res = []
for fold in (["28"] if mode == "xr" else ["28", "g"]):
    M, _, y, rq = members(fold); X = np.stack([M[k] for k in K], 1); a, b = X @ np.array([w0[k] for k in K]), X @ w
    uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]; rng = np.random.default_rng(0); xs = []
    for _ in range(200):
        i = np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]); xs.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    D = roc_auc_score(y, b) - roc_auc_score(y, a); lo, hi = np.quantile(xs, [.025, .975]); res.append((D, lo))
    print(f"fold {fold}: fixed {roc_auc_score(y, a):.5f} -> fitted {roc_auc_score(y, b):.5f} diff {D:+.5f} [{lo:+.5f},{hi:+.5f}]", flush=True)
print("VERDICT", "ACCEPT" if all(r[0] > 0 and r[1] > 0 for r in res) else "REJECT")
