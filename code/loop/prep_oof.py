"""Round 3 / E1 (eligible; host: train-only user/item statistics allowed, out-of-fold within train allowed).
Replaces the time-aware te_/ten_ of x2 with OUT-OF-FOLD statistics over ALL training days of the fold (5 folds grouped by user),
and adds the user id (feature5). Rows outside the fold's training days (validation day / test) get statistics from all fold-training days.
Writes work/cache/train_x2oof{27,28,g}.feather (folds: train 25-26 / 25-27 / 25-26) and test_x2oof.feather (train 25-28 -> test)."""
import polars as pl, numpy as np, datetime as dt
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
TE = ["feature5", "feature18", "feature23", "feature20", "feature12", "feature9", "feature7", "feature10", "feature14", "feature19", "feature11", "feature6", "feature21"]; PRIOR = 30.0; K = 5
x2 = pl.read_ipc("work/cache/train_x2.feather"); keep = [c for c in x2.columns if not c.startswith(("te_", "ten_"))]; x2 = x2.select(keep)
x2t = pl.read_ipc("work/cache/test_x2.feather").select(keep)
raw = pl.read_parquet("data/train.parquet", columns=TE); rawt = pl.read_parquet("data/test.parquet", columns=TE)
d = pl.read_ipc("work/cache/train.feather", columns=["date"])["date"].to_numpy(); y = pl.read_ipc("work/cache/train.feather", columns=["watched"])["watched"].to_numpy().astype(np.float64)
fold = (raw["feature5"].hash(seed=7).to_numpy() % K).astype(np.int64)
def stats(k, yy, m0):
    s = pl.DataFrame({"k": k, "y": yy}).drop_nulls("k").group_by("k").agg(pl.len().alias("n"), pl.col("y").sum().alias("s"))
    return s.with_columns(((pl.col("s") + PRIOR * m0) / (pl.col("n") + PRIOR)).alias("te"))
def look(k, st, scale=1.0):
    j = pl.DataFrame({"k": k}).join(st, on="k", how="left"); return j["te"].to_numpy().astype(np.float32), np.log1p(j["n"].fill_null(0).to_numpy() * scale).astype(np.float32)
def build(trmask, rk, rows_out):
    """trmask: fold-training rows of `raw`; rows_out: frame of keys to encode with full fold-training stats (non-training rows)."""
    out = {}; m0 = y[trmask].mean()
    for c in TE:
        t = np.full(len(raw), np.nan, np.float32); n = np.zeros(len(raw), np.float32); kc = raw[c]
        for f in range(K):
            fit = trmask & (fold != f); app = trmask & (fold == f)
            a, b = look(kc.filter(pl.Series(app)), stats(kc.filter(pl.Series(fit)), y[fit], m0), K / (K - 1)); t[app], n[app] = a, b
        st = stats(kc.filter(pl.Series(trmask)), y[trmask], m0)
        a, b = look(kc.filter(pl.Series(~trmask)), st); t[~trmask], n[~trmask] = a, b
        out[f"te_{c}"], out[f"ten_{c}"] = t, n
        if rows_out is not None: rk[f"te_{c}"], rk[f"ten_{c}"] = look(rows_out[c], st)
        print(c, "cover train", np.isfinite(t[trmask]).mean().round(3), "non-train", np.isfinite(t[~trmask]).mean().round(3), flush=True)
    return out
D = lambda s: np.datetime64(s)
for tag, trm in (("27", d < D("2026-10-27")), ("28", d < D("2026-10-28")), ("g", d < D("2026-10-27"))):
    o = build(trm, None, None); x2.hstack(pl.DataFrame(o)).write_ipc(f"work/cache/train_x2oof{tag}.feather"); print("wrote", tag, flush=True)
rk = {}; o = build(np.ones(len(raw), bool), rk, rawt)
x2.hstack(pl.DataFrame(o)).write_ipc("work/cache/train_x2ooffull.feather"); x2t.hstack(pl.DataFrame(rk)).write_ipc("work/cache/test_x2oof.feather"); print("done")
