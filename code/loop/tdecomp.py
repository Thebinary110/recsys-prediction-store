"""#40 step 1: decompose the EXISTING forward-chained teacher (work/teacher_fc.py, recipe unchanged: same features, params, seed, user groups, days)
into z_T = bias + z_row + z_context using XGBoost's additive raw-margin feature contributions (pred_contribs).
 row-visible features  = teacher columns that also exist in train.feather / train_x2.feather (the student's own inputs)
 contextual features   = every other teacher column (xr_ / xs_ ... cross-row columns)
Checks: contributions reconstruct the raw margin; the re-fitted teacher reproduces work/cache/teacher_fc.npy.
Output work/cache/tdec.npz (bias, zrow, zctx; NaN on 28 Oct). Attribution is an additive explanation, not a causal split."""
import polars as pl, numpy as np, xgboost as xgb, gc, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
def log(*a): print(dt.datetime.now().strftime("%F %T"), *a, flush=True)
SRC = ["work/cache/train.feather", "work/cache/train_x9xr.feather"]; drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"}
cols = [(f, c) for f in SRC for c in pl.read_ipc_schema(f) if c not in drop]; feats = [c for _, c in cols]; assert len(set(feats)) == len(feats)   # same column order as work/teacher_fc.py
rowvis = set(pl.read_ipc_schema("work/cache/train.feather")) | set(pl.read_ipc_schema("work/cache/train_x2.feather")); isrow = np.array([c in rowvis for c in feats])
_h = pl.read_ipc(SRC[0], columns=["watched", "date"]); y = _h["watched"].to_numpy(); d = _h["date"].to_numpy(); X = np.empty((len(y), len(feats)), np.float32)
for f in SRC:
    js = [j for j, (g_, _) in enumerate(cols) if g_ == f]
    for i in range(0, len(js), 100): X[:, js[i:i + 100]] = pl.read_ipc(f, columns=[feats[j] for j in js[i:i + 100]]).to_numpy().astype(np.float32)
gc.collect()
g = (pl.read_parquet("data/train.parquet", columns=["feature5"])["feature5"].hash(seed=11) % 4).to_numpy()
P = dict(objective="binary:logistic", tree_method="hist", device="cuda", learning_rate=0.03, max_depth=8, min_child_weight=50, subsample=0.8, colsample_bytree=0.3, reg_lambda=20, max_bin=256, seed=0)
n = len(y); bias, zrow, zctx = (np.full(n, np.nan, np.float32) for _ in range(3))
import os
if os.path.exists("work/cache/tdec.npz"): _z = np.load("work/cache/tdec.npz"); bias, zrow, zctx = _z["bias"].copy(), _z["zrow"].copy(), _z["zctx"].copy(); log(f"resuming: {int(np.isfinite(zrow).sum())} rows already decomposed")
log(f"teacher features {len(feats)}: row-visible {isrow.sum()}, contextual {(~isrow).sum()}"); worst = 0.0
for D in ("2026-10-25", "2026-10-26", "2026-10-27"):
    D = np.datetime64(D)
    for k in range(4):
        fit = (d < D) | ((d == D) & (g != k)); idx = np.where((d == D) & (g == k))[0]
        if np.isfinite(zrow[idx]).all(): continue
        m = xgb.train(P, xgb.QuantileDMatrix(X[fit], y[fit], feature_names=feats), 900); gc.collect()
        for i in range(0, len(idx), 40000):
            j = idx[i:i + 40000]; dm = xgb.DMatrix(X[j], feature_names=feats); C = m.predict(dm, pred_contribs=True); mg = m.predict(dm, output_margin=True)
            worst = max(worst, float(np.abs(C.sum(1) - mg).max())); bias[j] = C[:, -1]; zrow[j] = C[:, :-1][:, isrow].sum(1); zctx[j] = C[:, :-1][:, ~isrow].sum(1)
        del m; gc.collect(); np.savez("work/cache/tdec.npz", bias=bias, zrow=zrow, zctx=zctx); log(f"day {D} group {k}: scored {len(idx)}, max |sum of contributions - raw margin| so far {worst:.2e}")
    np.savez("work/cache/tdec.npz", bias=bias, zrow=zrow, zctx=zctx)
ok = np.isfinite(zrow); z = (bias + zrow + zctx)[ok]; p = 1 / (1 + np.exp(-z)); old = np.load("work/cache/teacher_fc.npy")[ok]; sg = lambda v: 1 / (1 + np.exp(-v))
log(f"reconstruction: max |contrib sum - margin| {worst:.2e} | vs stored teacher_fc.npy: corr {np.corrcoef(p, old)[0, 1]:.6f}, max abs diff {np.abs(p - old).max():.4f}, mean abs diff {np.abs(p - old).mean():.5f}")
log(f"variance of the teacher logit: row part {zrow[ok].var():.3f}, context part {zctx[ok].var():.3f}, covariance {np.cov(zrow[ok], zctx[ok])[0, 1]:+.3f}, total {z.var():.3f}")
log(f"AUC on the target rows (25-27 Oct): full teacher {roc_auc_score(y[ok], z):.5f} | row part only {roc_auc_score(y[ok], zrow[ok]):.5f} | context part only {roc_auc_score(y[ok], zctx[ok]):.5f}")
