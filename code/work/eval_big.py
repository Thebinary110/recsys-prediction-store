"""All bagged components on both folds + blend weights learned on one fold and scored on the other.
Components (rank-mean over seeds): H3 xgb3 hard (6), H5 xgb5 hard (3), HL lgb3 hard (3), HN nn3 hard (8), D3/D5/DL/DN distilled.
Fixed candidates: A2 = .4 H3 + .4 H5 + .1 HL + .1 HN; B2 = .5 A2 + .5 (.4 D3 + .4 D5 + .1 DL + .1 DN).
Learned weights: simplex weights over the components maximising AUC on fold X (300k-row subsample, Nelder-Mead on softmax
parameters), applied unchanged to fold Y. 'hard' = 4 hard components only (no distillation); 'all' = 8 components."""
import numpy as np, polars as pl, sys
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
from scipy.optimize import minimize
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); yy = T["watched"].to_numpy()
F = {}
for day, dd in (("2026-10-27", "27"), ("2026-10-28", "28")):
    va = d == np.datetime64(day); y = yy[va]; f = dd == "27"
    def bag(names): return np.mean([rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y) for n in names], 0)
    C = {"H3": bag(["xgb3_f27" if f else "xgb3"] + [f"xgb3_s{s}_{dd}" for s in range(1, 6)]), "H5": bag(["xgb5_27" if f else "xgb5"] + [f"xgb5_s{s}_{dd}" for s in (1, 2)]),
         "HL": bag(["lgb3_27" if f else "lgb3"] + [f"lgb3_s{s}_{dd}" for s in (1, 2)]), "HN": bag(["nn3_27" if f else "nn3"] + [f"nn3_s{s}_{dd}" for s in range(1, 8)]),
         "D3": bag([f"fc_s0.75_{dd}"] + [f"fc75_s{s}_{dd}" for s in range(1, 6)]), "D5": bag([f"fc_xgb5_{dd}"] + [f"fc5_s{s}_{dd}" for s in (1, 2)]),
         "DL": bag([f"fc_lgb3_{dd}"] + [f"fclgb_s{s}_{dd}" for s in (1, 2)]), "DN": bag([f"fc_nn3_{dd}"] + [f"fcnn_s{s}_{dd}" for s in range(1, 8)])}
    one = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y)
    bl1 = 0.4 * one("xgb3_f27" if f else "xgb3") + 0.4 * one("xgb5_27" if f else "xgb5") + 0.1 * one("lgb3_27" if f else "lgb3") + 0.1 * one("nn3_27" if f else "nn3")
    rq = T["request_id"].filter(pl.Series(va)).cast(pl.Categorical).to_physical().to_numpy(); uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
    rng = np.random.default_rng(0); draws = [np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]) for _ in range(300)]
    F[dd] = dict(y=y, C=C, bl1=bl1, draws=draws)
def learn(dd, keys):
    f = F[dd]; ix = np.random.default_rng(1).choice(len(f["y"]), 300000, replace=False); M = np.stack([f["C"][k][ix] for k in keys], 1); y = f["y"][ix]
    sm = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    r = minimize(lambda z: -roc_auc_score(y, M @ sm(z)), np.zeros(len(keys)), method="Nelder-Mead", options=dict(maxiter=400, xatol=1e-3, fatol=1e-7)); return sm(r.x)
def rep(dd, tag, p):
    f = F[dd]; A = lambda q, i=slice(None): roc_auc_score(f["y"][i], q[i]); x = np.array([A(p, i) - A(f["bl1"], i) for i in f["draws"]])
    print(f"  {dd} {tag:44s} AUC {A(p):.5f}  vs bl1 {A(p) - A(f['bl1']):+.5f} [{np.quantile(x, .025):+.5f}, {np.quantile(x, .975):+.5f}]", flush=True)
HK, AK = ["H3", "H5", "HL", "HN"], ["H3", "H5", "HL", "HN", "D3", "D5", "DL", "DN"]
for dd in ("27", "28"):
    f = F[dd]; C = f["C"]; print(dd, "bl1", f"{roc_auc_score(f['y'], f['bl1']):.5f}", "| bagged components:", "  ".join(f"{k} {roc_auc_score(f['y'], v):.5f}" for k, v in C.items()), flush=True)
    A2 = .4 * C["H3"] + .4 * C["H5"] + .1 * C["HL"] + .1 * C["HN"]; B2 = .5 * A2 + .5 * (.4 * C["D3"] + .4 * C["D5"] + .1 * C["DL"] + .1 * C["DN"])
    rep(dd, "A2 fixed weights, all four bagged (hard)", A2); rep(dd, "B2 fixed weights, all bagged (hard+dist)", B2)
for src, dst in (("27", "28"), ("28", "27")):
    for tag, keys in (("hard", HK), ("all", AK)):
        w = learn(src, keys); rep(dst, f"weights learned on {src} [{tag}] " , sum(wi * F[dst]["C"][k] for wi, k in zip(w, keys))); print("      weights:", " ".join(f"{k} {wi:.2f}" for k, wi in zip(keys, w)), flush=True)
