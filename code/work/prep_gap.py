"""Gap fold (train 25-26 Oct -> score 28 Oct, 27 Oct unused), mirroring test days 2-3 days after training.
Writes work/cache/train_x2g.feather = x2 with te_* / ten_* of 28 Oct rows recomputed from days < 27 Oct only (27 Oct labels
never touch the fold). Training rows (25-26 Oct) keep their x2 values (they already use only earlier days).
Also writes work/cache/teacher_fc_gap.npy for trainers that filter to the fold (rows of 25, 26, 28 Oct in file order; 28 = 0)."""
import polars as pl, numpy as np
PRIOR = 30.0; TE = ["feature18", "feature23", "feature20", "feature12", "feature9", "feature7", "feature10", "feature14", "feature19", "feature11", "feature6", "feature21"]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched"]); d = T["date"].to_numpy(); y = T["watched"].to_numpy().astype(np.float64)
raw = pl.read_parquet("data/train.parquet", columns=TE); X = pl.read_ipc("work/cache/train_x2.feather")
hist, v = d < np.datetime64("2026-10-27"), d == np.datetime64("2026-10-28"); m0 = y[hist].mean(); new = {}
for c in TE:
    st = pl.DataFrame({"k": raw[c].filter(pl.Series(hist)), "y": y[hist]}).drop_nulls("k").group_by("k").agg(pl.len().alias("n"), pl.col("y").sum().alias("s"))
    j = pl.DataFrame({"k": raw[c].filter(pl.Series(v))}).join(st, on="k", how="left"); n = j["n"].fill_null(0).to_numpy().astype(np.float64)
    te = ((j["s"].fill_null(0).to_numpy() + PRIOR * m0) / (n + PRIOR)).astype(np.float32); te[j["n"].is_null().to_numpy()] = np.nan
    a, b = X[f"te_{c}"].to_numpy().copy(), X[f"ten_{c}"].to_numpy().copy(); old = np.isfinite(a[v]).mean(); a[v], b[v] = te, np.log1p(n).astype(np.float32)
    new[f"te_{c}"], new[f"ten_{c}"] = a, b; print(f"{c}: 28 Oct coverage with 27 Oct history {old:.3f} -> without {np.isfinite(a[v]).mean():.3f}")
X.with_columns([pl.Series(k, w) for k, w in new.items()]).write_ipc("work/cache/train_x2g.feather")
t = np.load("work/cache/teacher_fc.npy"); keep = (d < np.datetime64("2026-10-27")) | v; g = t[keep].copy(); g[d[keep] == np.datetime64("2026-10-28")] = 0.0
assert np.isfinite(g).all(); np.save("work/cache/teacher_fc_gap.npy", g.astype(np.float32)); print("teacher_fc_gap rows", len(g))
