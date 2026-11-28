"""NON-ELIGIBLE TRACK, sixth set: x12xr = x10xr + (a) appearance counts of the post / creator / user in time windows
after and before the row (60 s, 10 min, 1 h, 6 h); (b) longer post-appearance lags (20, 50 forward; 2, 10 backward) for
the 30 best screened columns; (c) the same next/previous deltas keyed by creator (feature23) for those columns."""
import polars as pl, numpy as np, json
keep = json.load(open("work/cache/xq_cols.json"))[:30]
def win(code, t, W):
    key = code.astype(np.int64) * 10**13 + t; o = np.argsort(key, kind="stable"); ks = key[o]; out_n = np.empty(len(key), np.float32); out_p = np.empty(len(key), np.float32)
    hi = np.searchsorted(ks, ks + W, side="right"); eq_hi = np.searchsorted(ks, ks, side="right"); lo = np.searchsorted(ks, ks - W, side="left"); eq_lo = np.searchsorted(ks, ks, side="left")
    out_n[o] = hi - eq_hi; out_p[o] = eq_lo - lo; return out_n, out_p
def build(n):
    r = pl.concat([pl.read_parquet(f"data/{n}.parquet", columns=["feature18", "feature23", "feature5", "feature1"]), pl.read_ipc(f"work/cache/{n}.feather", columns=keep)], how="horizontal").with_row_index("_i").with_columns(pl.col("feature1").dt.epoch("ms").alias("t"))
    t = r["t"].to_numpy(); out = {}
    for k, tag in (("feature18", "post"), ("feature23", "creator"), ("feature5", "user")):
        code = r[k].fill_null("~").cast(pl.Categorical).to_physical().to_numpy()
        for W, wn in ((60_000, "1m"), (600_000, "10m"), (3_600_000, "1h"), (21_600_000, "6h")):
            a, b = win(code, t, W); out[f"xw_{tag}_next_{wn}"] = a; out[f"xw_{tag}_prev_{wn}"] = b
    x = pl.DataFrame(out)
    def deltas(key, lagsf, lagsb, tag):
        q = r.group_by([key, "t"]).agg([pl.col(c).mean() for c in keep]).sort([key, "t"]); e = []
        for c in keep:
            e += [(pl.col(c).shift(-k).over(key) - pl.col(c)).alias(f"xw_{tag}_dn{k}_{c}") for k in lagsf] + [(pl.col(c) - pl.col(c).shift(k).over(key)).alias(f"xw_{tag}_dp{k}_{c}") for k in lagsb]
        e += [(pl.col("t").shift(-k).over(key) - pl.col("t")).alias(f"xw_{tag}_dtn{k}") for k in lagsf] + [(pl.col("t") - pl.col("t").shift(k).over(key)).alias(f"xw_{tag}_dtp{k}") for k in lagsb]
        q = q.with_columns(e); j = r.select("_i", key, "t").join(q.select([key, "t"] + [c for c in q.columns if c.startswith("xw_")]), on=[key, "t"], how="left").sort("_i")
        return j.select([c for c in j.columns if c.startswith("xw_")]).cast(pl.Float32)
    x = pl.concat([x, deltas("feature18", (20, 50), (2, 10), "p"), deltas("feature23", (1, 5), (1,), "c")], how="horizontal"); print(n, x.shape, flush=True)
    pl.concat([pl.read_ipc(f"work/cache/{n}_x10xr.feather"), x], how="horizontal").write_ipc(f"work/cache/{n}_x12xr.feather")
build("train"); build("test")
