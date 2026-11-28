"""#40 step 2: projected teacher target for fold F (27 | 28 | g). z_target = bias + z_row + E[z_context | row features], where the projection is
an xgb regressor on the STUDENT's own features (train.feather + x2 / x2g, ids dropped), cross-fitted by USER over the fold's training rows only
(4 user groups; a row's projection never comes from a model that saw the same user or request). Writes work/cache/teacher_proj_<F>.npy in the
layout train_xgb.py expects for TEACHER (rows with date <= validation day, minus the skipped day; validation-day entries are unused = 0)."""
import polars as pl, numpy as np, xgboost as xgb, sys, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
def log(*a): print(dt.datetime.now().strftime("%F %T"), *a, flush=True)
F = sys.argv[1]; vd = np.datetime64("2026-10-28" if F in ("28", "g") else "2026-10-27"); x2 = "x2g" if F == "g" else "x2"
A = pl.read_ipc("work/cache/train.feather"); B = pl.read_ipc(f"work/cache/train_{x2}.feather"); d = A["date"].to_numpy(); y = A["watched"].to_numpy()
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"}
X = pl.concat([A.select([c for c in A.columns if c not in drop]), B], how="horizontal").to_numpy().astype(np.float32)
raw = pl.read_parquet("data/train.parquet", columns=["feature5", "request_id"]); u = pl.when(raw["feature5"].is_null()).then(pl.lit("r_") + raw["request_id"]).otherwise(pl.lit("u_") + raw["feature5"]); h = (raw.with_columns(u.alias("u"))["u"].hash(seed=5) % 4).to_numpy()
tr = d < vd
if F == "g": tr &= d != np.datetime64("2026-10-27")
Z = np.load("work/cache/tdec.npz"); bias, zrow, zctx = Z["bias"], Z["zrow"], Z["zctx"]; assert np.isfinite(zctx[tr]).all()
P = dict(objective="reg:squarederror", tree_method="hist", device="cuda", learning_rate=0.05, max_depth=8, min_child_weight=100, subsample=0.8, colsample_bytree=0.3, reg_lambda=20, max_bin=256)
hat = np.full(len(d), np.nan, np.float32)
for k in range(4):
    fit, oof = tr & (h != k), tr & (h == k); m = xgb.train(P, xgb.QuantileDMatrix(X[fit], zctx[fit], max_bin=256), 400); hat[oof] = m.predict(xgb.DMatrix(X[oof])); del m; log(f"fold {F} part {k} done")
sg = lambda v: 1 / (1 + np.exp(-v)); r2 = 1 - ((zctx[tr] - hat[tr]) ** 2).sum() / ((zctx[tr] - zctx[tr].mean()) ** 2).sum(); zt = bias + zrow + hat; full = bias + zrow + zctx
log(f"fold {F}: training rows {tr.sum()} | projection of the context part: R2 {r2:.3f}, corr {np.corrcoef(zctx[tr], hat[tr])[0, 1]:.3f} | context variance {zctx[tr].var():.3f} -> projected {hat[tr].var():.3f}")
log(f"  AUC vs labels on the training rows: full teacher {roc_auc_score(y[tr], full[tr]):.5f} | projected target {roc_auc_score(y[tr], zt[tr]):.5f} | row part only {roc_auc_score(y[tr], zrow[tr]):.5f}")
log(f"  mean target: full teacher {sg(full[tr]).mean():.4f}, projected {sg(zt[tr]).mean():.4f}, label rate {y[tr].mean():.4f}")
keep = d <= vd
if F == "g": keep &= d != np.datetime64("2026-10-27")
o = np.where(tr, sg(zt), 0.0).astype(np.float32)[keep]; np.save(f"work/cache/teacher_proj_{'gap' if F == 'g' else F}.npy", o); log("wrote", f"teacher_proj_{'gap' if F == 'g' else F}.npy", len(o))
