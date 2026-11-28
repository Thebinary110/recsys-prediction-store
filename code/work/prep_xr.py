"""NON-ELIGIBLE TRACK (cross-row features; the host's Important Note excludes these from prizes). x5xr = x2 + features
computed across rows of the same file: request / user sizes, position and time gaps inside the request and the user's
timeline, within-request ranks and means of strong row features, in-file frequency of post / creator ids."""
import polars as pl, numpy as np
TOP = ["feature54", "feature493", "feature418", "feature419", "feature352", "feature358", "feature515", "feature490", "feature484", "feature417"]
def build(n):
    r = pl.read_parquet(f"data/{n}.parquet", columns=["request_id", "feature5", "feature1", "feature18", "feature23", "feature20", "feature12"])
    r = pl.concat([r, pl.read_ipc(f"work/cache/{n}.feather", columns=TOP)], how="horizontal").with_row_index("_i")
    t = pl.col("feature1").dt.epoch("ms"); R, U = "request_id", "feature5"
    e = [pl.len().over(R).alias("xr_req_n"), pl.len().over(U).alias("xr_usr_n"), pl.col(R).n_unique().over(U).alias("xr_usr_nreq"),
         t.rank("ordinal").over(R).alias("xr_req_pos"), (t - t.min().over(R)).alias("xr_req_dt_first"), (t.max().over(R) - t).alias("xr_req_dt_last"),
         (t.max().over(R) - t.min().over(R)).alias("xr_req_span"), t.rank("ordinal").over(U).alias("xr_usr_pos"), (t - t.min().over(U)).alias("xr_usr_dt_first"),
         (t.max().over(U) - t).alias("xr_usr_dt_last"), (t.max().over(U) - t.min().over(U)).alias("xr_usr_span"),
         pl.col("feature18").n_unique().over(R).alias("xr_req_nposts"), pl.col("feature18").n_unique().over(U).alias("xr_usr_nposts"),
         pl.col("feature23").n_unique().over(U).alias("xr_usr_ncreators"), pl.len().over([U, "feature18"]).alias("xr_usr_post_n"), pl.len().over([U, "feature23"]).alias("xr_usr_creator_n"),
         pl.len().over("feature18").alias("xr_post_n"), pl.len().over("feature23").alias("xr_creator_n"), pl.len().over("feature20").alias("xr_f20_n"), pl.len().over("feature12").alias("xr_f12_n"),
         pl.col(U).n_unique().over("feature18").alias("xr_post_nusers")]
    for c in TOP:
        e += [pl.col(c).rank("average").over(R).alias(f"xr_rk_{c}"), pl.col(c).mean().over(R).alias(f"xr_rm_{c}"), pl.col(c).mean().over(U).alias(f"xr_um_{c}"), pl.col(c).std().over(U).alias(f"xr_us_{c}")]
    d = r.with_columns(e).sort([U, "feature1"]).with_columns((t - t.shift(1).over(U)).alias("xr_usr_dt_prev"), (t.shift(-1).over(U) - t).alias("xr_usr_dt_next"),
                                                           (t - t.shift(1).over(R)).alias("xr_req_dt_prev"), (t.shift(-1).over(R) - t).alias("xr_req_dt_next")).sort("_i")
    d = d.with_columns((pl.col("xr_req_pos") / pl.col("xr_req_n")).alias("xr_req_relpos"), (pl.col("xr_usr_pos") / pl.col("xr_usr_n")).alias("xr_usr_relpos"))
    x = d.select([c for c in d.columns if c.startswith("xr_")]).cast(pl.Float32)
    pl.concat([pl.read_ipc(f"work/cache/{n}_x2.feather"), x], how="horizontal").write_ipc(f"work/cache/{n}_x5xr.feather"); print(n, x.shape, flush=True)
build("train"); build("test")
