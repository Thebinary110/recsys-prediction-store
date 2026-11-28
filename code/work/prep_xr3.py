"""NON-ELIGIBLE TRACK, third set: x8xr = x6xr + change of every user-side numeric column between this request and the
user's next / previous request (user counters that move after an interaction), with the time gaps."""
import polars as pl, numpy as np, json
ft = json.load(open("work/cache/ftype.json"))
def build(n):
    sch = pl.read_ipc_schema(f"work/cache/{n}.feather"); ucols = [c for c, t in ft.items() if t == "user" and c in sch and c != "feature3"]
    r = pl.concat([pl.read_parquet(f"data/{n}.parquet", columns=["request_id", "feature5", "feature1"]), pl.read_ipc(f"work/cache/{n}.feather", columns=ucols)], how="horizontal").with_row_index("_i")
    q = r.group_by(["feature5", "request_id"]).agg([pl.col("feature1").first().dt.epoch("ms").alias("t")] + [pl.col(c).first() for c in ucols]).sort(["feature5", "t"])
    e = []
    for c in ucols:
        e += [(pl.col(c).shift(-1).over("feature5") - pl.col(c)).alias(f"xu_dn_{c}"), (pl.col(c) - pl.col(c).shift(1).over("feature5")).alias(f"xu_dp_{c}")]
    q = q.with_columns(e).with_columns(pl.sum_horizontal([(pl.col(f"xu_dn_{c}").fill_null(0) != 0).cast(pl.Int16) for c in ucols]).alias("xu_n_changed_next"),
                                       pl.sum_horizontal([(pl.col(f"xu_dp_{c}").fill_null(0) != 0).cast(pl.Int16) for c in ucols]).alias("xu_n_changed_prev"))
    x = r.select("_i", "feature5", "request_id").join(q.select(["feature5", "request_id"] + [c for c in q.columns if c.startswith("xu_")]), on=["feature5", "request_id"], how="left").sort("_i")
    x = x.select([c for c in x.columns if c.startswith("xu_")]).cast(pl.Float32)
    print(n, x.shape, "rows with a next request", float(x["xu_dn_" + ucols[0]].is_not_null().mean()), flush=True)
    pl.concat([pl.read_ipc(f"work/cache/{n}_x6xr.feather"), x], how="horizontal").write_ipc(f"work/cache/{n}_x8xr.feather")
build("train"); build("test")
