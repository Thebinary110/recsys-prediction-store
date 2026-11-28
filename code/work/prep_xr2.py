"""NON-ELIGIBLE TRACK, second set: x6xr = x5xr + timeline features (k-th next/previous row gaps in the user's stream,
request order inside the user, neighbouring-request sizes and gaps, lead/lag of strong row features inside the request)."""
import polars as pl, numpy as np
TOP = ["feature54", "feature493", "feature418", "feature419", "feature352", "feature358"]
def build(n):
    r = pl.read_parquet(f"data/{n}.parquet", columns=["request_id", "feature5", "feature1", "feature18", "feature23"])
    r = pl.concat([r, pl.read_ipc(f"work/cache/{n}.feather", columns=TOP)], how="horizontal").with_row_index("_i")
    R, U = "request_id", "feature5"; r = r.with_columns(pl.col("feature1").dt.epoch("ms").alias("t")).sort([U, "t"])
    e = []
    for k in (2, 3, 5, 10, 20):
        e += [(pl.col("t").shift(-k).over(U) - pl.col("t")).alias(f"xs_usr_dt_next{k}"), (pl.col("t") - pl.col("t").shift(k).over(U)).alias(f"xs_usr_dt_prev{k}")]
    e += [(pl.col("feature18").shift(-1).over(U) == pl.col("feature18")).cast(pl.Float32).alias("xs_same_post_next"), (pl.col("feature18").shift(1).over(U) == pl.col("feature18")).cast(pl.Float32).alias("xs_same_post_prev"),
          (pl.col("feature23").shift(-1).over(U) == pl.col("feature23")).cast(pl.Float32).alias("xs_same_creator_next"), (pl.col("feature23").shift(1).over(U) == pl.col("feature23")).cast(pl.Float32).alias("xs_same_creator_prev"),
          (pl.col(R).shift(-1).over(U) == pl.col(R)).cast(pl.Float32).alias("xs_same_req_next"), (pl.col(R).shift(1).over(U) == pl.col(R)).cast(pl.Float32).alias("xs_same_req_prev"),
          pl.col("feature1").dt.hour().n_unique().over(U).alias("xs_usr_nhours"), pl.col("feature1").dt.date().n_unique().over(U).alias("xs_usr_ndays")]
    for c in TOP:
        e += [(pl.col(c).shift(-1).over(U) - pl.col(c)).alias(f"xs_d_next_{c}"), (pl.col(c) - pl.col(c).shift(1).over(U)).alias(f"xs_d_prev_{c}"), (pl.col(c) - pl.col(c).mean().over(U)).alias(f"xs_dev_usr_{c}"), (pl.col(c) - pl.col(c).mean().over(R)).alias(f"xs_dev_req_{c}")]
    d = r.with_columns(e)
    q = d.group_by([U, R]).agg(pl.col("t").min().alias("q0"), pl.col("t").max().alias("q1"), pl.len().alias("qn")).sort([U, "q0"]).with_columns(
        pl.col("q0").rank("ordinal").over(U).alias("xs_req_idx"), (pl.len().over(U) - pl.col("q0").rank("ordinal").over(U)).alias("xs_req_remaining"),
        (pl.col("q0").shift(-1).over(U) - pl.col("q1")).alias("xs_gap_next_req"), (pl.col("q0") - pl.col("q1").shift(1).over(U)).alias("xs_gap_prev_req"),
        pl.col("qn").shift(-1).over(U).alias("xs_next_req_n"), pl.col("qn").shift(1).over(U).alias("xs_prev_req_n"), pl.col("qn").mean().over(U).alias("xs_usr_mean_req_n"), pl.col("qn").max().over(U).alias("xs_usr_max_req_n"))
    d = d.join(q.drop(["q0", "q1", "qn"]), on=[U, R], how="left").sort("_i")
    x = d.select([c for c in d.columns if c.startswith("xs_")]).cast(pl.Float32)
    pl.concat([pl.read_ipc(f"work/cache/{n}_x5xr.feather"), x], how="horizontal").write_ipc(f"work/cache/{n}_x6xr.feather"); print(n, x.shape, flush=True)
build("train"); build("test")
