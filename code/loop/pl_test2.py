"""#31 pseudo-label / self-training check for the ELIGIBLE track, gap fold (train 25-26 Oct -> 28 Oct, features x2g = history 25-26 only).
Day-28 non-lockbox requests are split by hash into halves A / B. Arms (novec xgb, tune15 params, fixed rounds, seed 0):
  base   : 25-26 hard labels
  plA    : + half A with base's soft predictions (no day-28 truth)  -> scored on B = honest inductive gain
  plAB   : + A and B with base's soft predictions                  -> scored on B = transductive (how it would be used on the test file)
Day-28 truth is used only for scoring half B. Request bootstrap B=200."""
import polars as pl, numpy as np, xgboost as xgb, datetime as dt, sys
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open("loop/out_pl2.log", "a").write(s + "\n")
T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x2g.feather")], how="horizontal")
d = T["date"]; lb_full = np.zeros(len(T), bool); lb_full[(d == dt.date(2026, 10, 28)).to_numpy()] = np.load("loop/lockbox_28.npy")
keep = ((d != dt.date(2026, 10, 27)) & (d <= dt.date(2026, 10, 28))).to_numpy() & ~lb_full; T = T.filter(pl.Series(keep))
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"} | set(open("loop/novec_drop.txt").read().strip().split(","))
vday_full = (d == dt.date(2026, 10, 28)).to_numpy(); tp_full = np.full(len(d), np.nan, np.float32); tp_full[vday_full] = np.mean([np.load(f"runs/XR_x8_s{k}_28/val_pred.npy") for k in range(3)], 0); tp = tp_full[keep]
feats = [c for c in T.columns if c not in drop]; y = T["watched"].to_numpy().astype(np.float32); va = (T["date"] == dt.date(2026, 10, 28)).to_numpy()
h = (T["request_id"].hash(seed=11) % 2).to_numpy(); A = va & (h == 0); Bm = va & (h == 1); rq = T["request_id"].to_numpy()[Bm]
X = T.select(feats).to_numpy().astype(np.float32); del T
log(f"#32 features {len(feats)} train rows {(~va).sum()} | A {A.sum()} B {Bm.sum()} rows")
P = dict(objective="binary:logistic", tree_method="hist", device="cuda", learning_rate=0.03, max_depth=8, min_child_weight=200.0, subsample=0.9, colsample_bytree=0.4,
         reg_lambda=20.0, reg_alpha=2.0, max_bin=256, seed=0)
def fit(mask, lab, rounds=(660, 800, 1000)):
    dm = xgb.QuantileDMatrix(X[mask], lab[mask], max_bin=256); m = xgb.train(P, dm, max(rounds)); return m
def pred(m, mask, r): return m.inplace_predict(X[mask], iteration_range=(0, r))
R = (660, 800, 1000); res = {}
m0 = fit(~va, y); res["base"] = {r: pred(m0, Bm, r) for r in R}
soft = y.copy(); soft[va] = tp[va]; log(f"teacher (cross-row xr8 3-seed, trained on days < 28) AUC on B {roc_auc_score(y[Bm], tp[Bm]):.5f}")                      # pseudo-labels from the base model at its reference round count
m1 = fit(~va | A, soft); res["plA"] = {r: pred(m1, Bm, r) for r in R}; del m1
m2 = fit(~va | A | Bm, soft); res["plAB"] = {r: pred(m2, Bm, r) for r in R}; del m2
yb = y[Bm]; u, inv = np.unique(rq, return_inverse=True); order = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
rng = np.random.default_rng(0)
def boot(a, b):
    D = []
    for _ in range(200):
        g = rng.integers(0, len(u), len(u)); idx = np.concatenate([order[st[k]:st[k + 1]] for k in g]); D.append(roc_auc_score(yb[idx], b[idx]) - roc_auc_score(yb[idx], a[idx]))
    return np.percentile(D, [2.5, 97.5])
for k in res: log(k, " ".join(f"r{r} {roc_auc_score(yb, res[k][r]):.5f}" for r in R))
ref = res["base"][max(R, key=lambda r: roc_auc_score(yb, res["base"][r]))]   # best base round count (favours base)
for k in ("plA", "plAB"):
    for r in R:
        lo, hi = boot(ref, res[k][r]); log(f"{k} r{r} vs best base: {roc_auc_score(yb, res[k][r]) - roc_auc_score(yb, ref):+.5f} [{lo:+.5f},{hi:+.5f}]")
log("PL_DONE")
