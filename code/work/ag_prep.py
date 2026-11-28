"""Writes slim per-fold AutoGluon inputs (float32, novec features): work/cache/ag_<fold>_tr.feather (+ __y, __g) and ag_<fold>_va.feather (+ __y).
Run once per fold in its own process so the AutoGluon process never holds the full feature table."""
import sys, numpy as np, polars as pl
fold = sys.argv[1]; x2 = "x2g" if fold == "g" else "x2"; vd = np.datetime64({"28": "2026-10-28", "g": "2026-10-28", "27": "2026-10-27"}.get(fold, "2026-11-30"))   # full: all train days
T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc(f"work/cache/train_{x2}.feather")], how="horizontal")
drop = {"watched", "date", "request_id", "id", "wday"} | set(open("loop/novec_drop.txt").read().strip().split(","))
feats = [c for c in T.columns if c not in drop]; d = T["date"].to_numpy(); tr = d < vd
if fold == "g": tr &= d != np.datetime64("2026-10-27")
sel = [pl.col(c).cast(pl.Float32) for c in feats]
T.filter(pl.Series(tr)).select(sel + [pl.col("watched").cast(pl.Int8).alias("__y"), (pl.col("request_id").hash(seed=3) % 5).alias("__g")]).write_ipc(f"work/cache/ag_{fold}_tr.feather")
if fold == "full":                                                   # "validation" file = the test rows (+ id), same feature columns
    S = pl.concat([pl.read_ipc("work/cache/test.feather"), pl.read_ipc("work/cache/test_x2.feather")], how="horizontal")
    S.select(sel + [pl.col("id")]).write_ipc("work/cache/ag_full_va.feather")
else:
    T.filter(pl.Series(d == vd)).select(sel + [pl.col("watched").cast(pl.Int8).alias("__y")]).write_ipc(f"work/cache/ag_{fold}_va.feather")
print(fold, len(feats), tr.sum(), (d == vd).sum())
