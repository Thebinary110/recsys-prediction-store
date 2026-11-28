"""#36b estimator quality: for each of the 7 estimated signals, per fold: R2, MAE, Pearson and Spearman of estimate vs actual on the validation day,
overall and split by seen / unseen user (user seen in the fold's fit days). Rows-per-user 'actual' on the validation day = the user's rows within that day."""
import polars as pl, numpy as np
from scipy.stats import spearmanr
raw = pl.read_parquet("data/train.parquet", columns=["feature5", "request_id"]); A = pl.read_ipc("work/cache/train.feather", columns=["date"]); d = A["date"].to_numpy()
ukey = pl.when(raw["feature5"].is_null()).then(pl.lit("r_") + raw["request_id"]).otherwise(pl.lit("u_") + raw["feature5"]); raw = raw.with_columns(ukey.alias("u"))
TG = ["xr_req_n", "usr_n_fit", "xr_req_relpos", "xr_rm_feature417", "xr_rm_feature515", "xr_rk_feature54", "xr_rk_feature417"]
Y0 = pl.read_ipc("work/cache/train_x10xr.feather", columns=[t for t in TG if t != "usr_n_fit"]).to_numpy().astype(np.float64)
for F in ("27", "28", "g"):
    vd = np.datetime64("2026-10-28" if F in ("28", "g") else "2026-10-27"); tr = d < vd
    if F == "g": tr &= d != np.datetime64("2026-10-27")
    va = d == vd; E = pl.read_ipc(f"work/cache/train_x2pe2{F}.feather", columns=["pe_" + t.replace("xr_", "") for t in TG]).to_numpy().astype(np.float64)[va]
    un = raw.filter(pl.Series(va)).join(raw.filter(pl.Series(va)).group_by("u").len(), on="u", how="left")["len"].to_numpy(); Y = np.insert(Y0[va], 1, un, axis=1); Y[:, :2] = np.log1p(Y[:, :2])
    su = raw["feature5"].filter(pl.Series(va)).is_in(raw["feature5"].filter(pl.Series(tr)).drop_nulls().unique().implode()).fill_null(False).to_numpy()
    print(f"\nfold {F}: fit rows {tr.sum()}, validation rows {va.sum()}, seen-user share {su.mean():.3f}")
    for j, t in enumerate(TG):
        o = []
        for nm, m in (("all", np.ones(len(su), bool)), ("seen user", su), ("unseen user", ~su)):
            ok = m & np.isfinite(Y[:, j]); a, e = Y[ok, j], E[ok, j]; o.append(f"{nm}: R2 {1 - ((a - e) ** 2).sum() / ((a - a.mean()) ** 2).sum():.3f} MAE {np.abs(a - e).mean():.3f} r {np.corrcoef(a, e)[0, 1]:.3f} rho {spearmanr(a[::3], e[::3])[0]:.3f}")
        print(f"  {t:18s} " + " | ".join(o), flush=True)
