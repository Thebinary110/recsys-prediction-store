"""NON-ELIGIBLE TRACK, fourth set: x9xr = x8xr + change of post-side columns between consecutive appearances of the same
post in the file (time-ordered over all users): next/previous delta, time gap and rate, for item-type numeric columns
and the strongest pair-type columns."""
import polars as pl, numpy as np, json
ft = json.load(open("work/cache/ftype.json"))
EXTRA = ["feature493", "feature418", "feature419", "feature352", "feature358", "feature515", "feature490", "feature484", "feature417", "feature430", "feature431", "feature410", "feature331", "feature511", "feature429", "feature416", "feature507", "feature492", "feature356", "feature510"]
def build(n):
    sch = pl.read_ipc_schema(f"work/cache/{n}.feather"); ic = [c for c, t in ft.items() if t == "item" and c in sch and sch[c] == pl.Float32] + EXTRA
    r = pl.concat([pl.read_parquet(f"data/{n}.parquet", columns=["feature18", "feature1"]), pl.read_ipc(f"work/cache/{n}.feather", columns=ic)], how="horizontal").with_row_index("_i")
    r = r.with_columns(pl.col("feature1").dt.epoch("ms").alias("t"))
    q = r.group_by(["feature18", "t"]).agg([pl.col(c).mean() for c in ic] + [pl.len().alias("m")]).sort(["feature18", "t"])
    e = [(pl.col("t").shift(-1).over("feature18") - pl.col("t")).alias("xp_dt_next"), (pl.col("t") - pl.col("t").shift(1).over("feature18")).alias("xp_dt_prev"),
         pl.col("m").alias("xp_same_ts_n"), pl.col("t").rank("ordinal").over("feature18").alias("xp_idx"), pl.len().over("feature18").alias("xp_nts")]
    for c in ic:
        e += [(pl.col(c).shift(-1).over("feature18") - pl.col(c)).alias(f"xp_dn_{c}"), (pl.col(c) - pl.col(c).shift(1).over("feature18")).alias(f"xp_dp_{c}"),
              (pl.col(c).shift(-3).over("feature18") - pl.col(c)).alias(f"xp_dn3_{c}")]
    q = q.with_columns(e)
    x = r.select("_i", "feature18", "t").join(q.select(["feature18", "t"] + [c for c in q.columns if c.startswith("xp_")]), on=["feature18", "t"], how="left").sort("_i")
    x = x.select([c for c in x.columns if c.startswith("xp_")]).cast(pl.Float32); print(n, x.shape, "next cover", float(x["xp_dt_next"].is_not_null().mean()), flush=True)
    pl.concat([pl.read_ipc(f"work/cache/{n}_x8xr.feather"), x], how="horizontal").write_ipc(f"work/cache/{n}_x9xr.feather")
build("train"); build("test")
