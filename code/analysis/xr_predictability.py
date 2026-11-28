"""How much of each top cross-row signal can a ROW-ONLY model predict? Regressor on row features (x2, novec drop), fit 25-26 Oct, scored on 27 Oct.
Also: AUC of the label using the TRUE cross-row value vs the row-predicted one (does the predictable part carry label signal?)."""
import polars as pl, numpy as np, xgboost as xgb
from sklearn.metrics import roc_auc_score, r2_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
tg = ["xr_req_n", "xr_req_nposts", "xr_rk_feature54", "xr_rk_feature352", "xr_rk_feature493", "xs_dev_usr_feature54", "xs_dev_req_feature54", "xr_um_feature54", "xr_um_feature352", "xs_usr_mean_req_n", "xr_usr_n"]
drop = set(open("loop/novec_drop.txt").read().strip().split(",")) | {"watched", "date", "request_id", "id", "wday"}
T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x2.feather")], how="horizontal")
feats = [c for c in T.columns if c not in drop]; d = T["date"].to_numpy(); y = T["watched"].to_numpy()
X = T.select(feats).to_numpy().astype(np.float32); del T
Z = pl.read_ipc("work/cache/train_x10xr.feather", columns=tg)
tr = d < np.datetime64("2026-10-27"); te = d == np.datetime64("2026-10-27")
dtr = xgb.QuantileDMatrix(X[tr], np.zeros(tr.sum(), np.float32), feature_names=feats, max_bin=256); dte = xgb.DMatrix(X[te], feature_names=feats)
P = dict(objective="reg:squarederror", tree_method="hist", device="cuda", learning_rate=0.08, max_depth=8, min_child_weight=100, subsample=0.8, colsample_bytree=0.4, max_bin=256)
print(f"{'cross-row signal':24s} {'R2 row-only':>11s} {'label AUC true':>14s} {'label AUC predicted':>19s}")
for c in tg:
    z = Z[c].to_numpy().astype(np.float32); z = np.where(np.isfinite(z), z, np.nanmedian(z))
    dtr.set_label(z[tr]); m = xgb.train(P, dtr, 400); p = m.predict(dte)
    a1 = roc_auc_score(y[te], z[te]); a2 = roc_auc_score(y[te], p)
    print(f"{c:24s} {r2_score(z[te], p):11.3f} {a1:14.4f} {a2:19.4f}", flush=True)
