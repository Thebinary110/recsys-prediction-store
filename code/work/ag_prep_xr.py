"""NON-ELIGIBLE: slim AutoGluon inputs on the 256 best cross-row + row columns (ExcelFormer column ranking, made on days before the validation day).
folds x27 / x28 / xfull -> work/cache/ag_<fold>_{tr,va}.feather (same layout as work/ag_prep.py)."""
import sys, json, numpy as np, polars as pl
fold = sys.argv[1]; vd = np.datetime64({"x27": "2026-10-27", "x28": "2026-10-28"}.get(fold, "2026-11-30"))
keep = json.load(open("work/cache/xf_cols_2026-10-27.json" if fold == "x27" else "work/cache/xf_cols.json"))[:256]
def load(n, extra):
    fa, fb = f"work/cache/{n}.feather", f"work/cache/{n}_x10xr.feather"; ca = [c for c in pl.read_ipc_schema(fa) if c in set(keep) | set(extra)]; cb = [c for c in pl.read_ipc_schema(fb) if c in keep and c not in ca]
    return pl.concat([pl.read_ipc(fa, columns=ca), pl.read_ipc(fb, columns=cb)], how="horizontal")
T = load("train", ["watched", "date", "request_id"]); d = T["date"].to_numpy(); tr = d < vd; sel = [pl.col(c).cast(pl.Float32) for c in keep]
T.filter(pl.Series(tr)).select(sel + [pl.col("watched").cast(pl.Int8).alias("__y"), (pl.col("request_id").hash(seed=3) % 5).alias("__g")]).write_ipc(f"work/cache/ag_{fold}_tr.feather")
if fold == "xfull": load("test", ["id"]).select(sel + [pl.col("id")]).write_ipc("work/cache/ag_xfull_va.feather")
else: T.filter(pl.Series(d == vd)).select(sel + [pl.col("watched").cast(pl.Int8).alias("__y")]).write_ipc(f"work/cache/ag_{fold}_va.feather")
print(fold, len(keep), tr.sum(), (d == vd).sum())
