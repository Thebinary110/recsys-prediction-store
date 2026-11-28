"""#36b privest (audited rebuild). Row-only ESTIMATES of 7 cross-row signals as features for the row model.
AUDIT (2026-11-22):
  * estimator INPUT = the row's own novec features (ids feature5/18/23/24 and raw vectors excluded) -> a function of one row.
  * estimator TARGETS never involve `watched` (work/prep_xr.py: counts, positions, ranks and means of feature columns over the request / user).
  * forward-chaining: estimators for fold F are fitted only on rows with date < F (gap fold: 25-26 Oct). Request-level targets are same-day by
    construction. The one cross-day target, rows-per-user, is RECOMPUTED here from the fit rows only (the cached xr_usr_n counted the whole train file).
  * out-of-fold for the fit rows is grouped by USER (feature5; missing -> request), so a row's estimate never comes from a model that saw the
    same user or the same request (v1 grouped by request only).
  * validation-day rows: mean of the 4 fold estimators, none of which saw that day.
usage: privest2.py <27|28|g> -> work/cache/train_x2pe2<F>.feather (= x2 / x2g + pe_*; rows outside the fold: NaN)"""
import polars as pl, numpy as np, xgboost as xgb, sys, datetime as dt
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
F = sys.argv[1]; vd = np.datetime64("2026-10-28" if F in ("28", "g") else "2026-10-27"); x2 = "x2g" if F == "g" else "x2"
TG = ["xr_req_n", "usr_n_fit", "xr_req_relpos", "xr_rm_feature417", "xr_rm_feature515", "xr_rk_feature54", "xr_rk_feature417"]
def log(*a): print(dt.datetime.now().strftime("%F %T"), *a, flush=True)
A = pl.read_ipc("work/cache/train.feather"); B = pl.read_ipc(f"work/cache/train_{x2}.feather"); d = A["date"].to_numpy()
raw = pl.read_parquet("data/train.parquet", columns=["feature5", "request_id"]); assert (raw["request_id"] == A["request_id"]).all()
ukey = pl.when(raw["feature5"].is_null()).then(pl.lit("r_") + raw["request_id"]).otherwise(pl.lit("u_") + raw["feature5"]); raw = raw.with_columns(ukey.alias("u")); h = (raw["u"].hash(seed=5) % 4).to_numpy()
tr = d < vd
if F == "g": tr &= d != np.datetime64("2026-10-27")
va = d == vd
cnt = raw.filter(pl.Series(tr)).group_by("u").len(); usr_n = raw.join(cnt, on="u", how="left")["len"].fill_null(0).to_numpy().astype(np.float32)     # rows per user among the FIT rows only
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"} | set(open("loop/novec_drop.txt").read().strip().split(","))
X = pl.concat([A.select([c for c in A.columns if c not in drop]), B.select([c for c in B.columns if c not in drop])], how="horizontal").to_numpy().astype(np.float32); del A
Y = pl.read_ipc("work/cache/train_x10xr.feather", columns=[t for t in TG if t != "usr_n_fit"]).to_numpy().astype(np.float32); Y = np.insert(Y, 1, usr_n, axis=1); Y[:, :2] = np.log1p(Y[:, :2])
P = dict(objective="reg:squarederror", tree_method="hist", device="cuda", learning_rate=0.06, max_depth=8, min_child_weight=100, subsample=0.8, colsample_bytree=0.4, max_bin=256)
out = np.full(Y.shape, np.nan, np.float32); out[va] = 0
for k in range(4):
    fit, oof = tr & (h != k), tr & (h == k); Xf = X[fit]; assert not set(raw["u"].filter(pl.Series(fit)).unique().to_list()) & set(raw["u"].filter(pl.Series(oof)).unique().to_list())
    for j, t in enumerate(TG):
        ok = np.isfinite(Y[fit, j]); m = xgb.train(P, xgb.QuantileDMatrix(Xf[ok], Y[fit, j][ok], max_bin=256), 300)
        out[oof, j] = m.predict(xgb.DMatrix(X[oof])); out[va, j] += m.predict(xgb.DMatrix(X[va])) / 4; del m
    log(f"fold {F} part {k} done (user-disjoint check passed)")
for j, t in enumerate(TG):
    r = []
    for msk in (tr, va):
        ok = msk & np.isfinite(Y[:, j]) & (np.ones(len(d), bool) if t != "usr_n_fit" or msk is tr else np.zeros(len(d), bool))
        r.append(1 - ((Y[ok, j] - out[ok, j]) ** 2).sum() / ((Y[ok, j] - Y[ok, j].mean()) ** 2).sum() if ok.sum() else float("nan"))
    log(f"  {t:20s} R2 oof {r[0]:.3f} val {r[1]:.3f}")
assert np.isnan(out[~(tr | va)]).all() and np.isfinite(out[tr | va]).all()
B.with_columns([pl.Series("pe_" + t.replace("xr_", ""), out[:, j]) for j, t in enumerate(TG)]).write_ipc(f"work/cache/train_x2pe2{F}.feather"); log("wrote", f"train_x2pe2{F}.feather", "fit rows", int(tr.sum()), "val rows", int(va.sum()))
