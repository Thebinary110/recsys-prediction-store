"""#36 privest: turn cross-row signals into ROW-ONLY features. For each cross-row target (known for every TRAIN row), an xgb regressor
row-only features -> target is trained on train rows only; its prediction for a row uses that row's features alone (a learned function,
like any model parameter), so inference stays row-independent. Leak-free scheme per evaluation fold F (27 / 28):
  rows with date < F : 4-fold out-of-fold by request hash (estimators trained on days < F only)
  rows with date == F: mean of the 4 fold estimators (never trained on day F)
Output work/cache/train_x2pe<F>.feather = x2 + pe_* (rows after F: NaN, unused). usage: privest.py <27|28>"""
import polars as pl, numpy as np, xgboost as xgb, sys, datetime as dt
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
F = sys.argv[1]; vd = np.datetime64(f"2026-10-{F}")
TG = ["xr_req_n", "xr_usr_n", "xr_req_relpos", "xr_rm_feature417", "xr_rm_feature515", "xr_rk_feature54", "xr_rk_feature417"]
def log(*a): print(dt.datetime.now().strftime("%F %T"), *a, flush=True)
A = pl.read_ipc("work/cache/train.feather"); B = pl.read_ipc("work/cache/train_x2.feather"); d = A["date"].to_numpy(); h = (A["request_id"].hash(seed=5) % 4).to_numpy()
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"} | set(open("loop/novec_drop.txt").read().strip().split(","))
X = pl.concat([A.select([c for c in A.columns if c not in drop]), B.select([c for c in B.columns if c not in drop])], how="horizontal").to_numpy().astype(np.float32); del A
Y = pl.read_ipc("work/cache/train_x10xr.feather", columns=TG).to_numpy().astype(np.float32); Y[:, :2] = np.log1p(Y[:, :2])
tr, va = d < vd, d == vd; P = dict(objective="reg:squarederror", tree_method="hist", device="cuda", learning_rate=0.06, max_depth=8, min_child_weight=100, subsample=0.8, colsample_bytree=0.4, max_bin=256)
out = np.full(Y.shape, np.nan, np.float32); out[va] = 0
for k in range(4):
    fit = tr & (h != k) ; oof = tr & (h == k); Xf = X[fit]
    for j, t in enumerate(TG):
        ok = np.isfinite(Y[fit, j]); m = xgb.train(P, xgb.QuantileDMatrix(Xf[ok], Y[fit, j][ok], max_bin=256), 300)
        out[oof, j] = m.inplace_predict(X[oof]); out[va, j] += m.inplace_predict(X[va]) / 4; del m
    log(f"fold {F} part {k} done")
for j, t in enumerate(TG):
    for nm, msk in (("oof", tr), ("val", va)):
        ok = msk & np.isfinite(Y[:, j]); r2 = 1 - ((Y[ok, j] - out[ok, j]) ** 2).sum() / ((Y[ok, j] - Y[ok, j].mean()) ** 2).sum(); log(f"  {t:20s} {nm} R2 {r2:.3f}")
B.with_columns([pl.Series(f"pe_{t[3:]}", out[:, j]) for j, t in enumerate(TG)]).write_ipc(f"work/cache/train_x2pe{F}.feather"); log("wrote", f"train_x2pe{F}.feather")
