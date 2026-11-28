"""ELIGIBLE TRACK: x11 = x2 + lookups learned from TRAIN only, applied to each row on its own (no other scored rows):
(a) time-aware watch rate of the user id (feature5) from earlier train days;
(b) per-post state table = the post's last known counter values and timestamp in train (for a train row: last state
    before the row's day; for a test row: last state in train). Features: row value - stored value, time since.
Both are model parameters keyed by an id in the row, like the target statistics in prep2.py."""
import polars as pl, numpy as np, json
ft = json.load(open("work/cache/ftype.json")); sch = pl.read_ipc_schema("work/cache/train.feather")
cols = [c for c, t in ft.items() if t == "item" and c in sch and sch[c] == pl.Float32] + [c for c in json.load(open("work/cache/xq_cols.json"))[:45]]; cols = list(dict.fromkeys(cols))
def load(n):
    return pl.concat([pl.read_parquet(f"data/{n}.parquet", columns=["feature18", "feature5", "feature1"] + (["watched"] if n == "train" else [])), pl.read_ipc(f"work/cache/{n}.feather", columns=cols)], how="horizontal").with_row_index("_i").with_columns(pl.col("feature1").dt.epoch("ms").alias("t"))
tr, te = load("train"), load("test")
st = tr.group_by(["feature18", "t"]).agg([pl.col(c).mean().alias(f"s_{c}") for c in cols] + [pl.len().alias("s_n"), pl.col("watched").sum().alias("s_w")]).sort("t")
st = st.with_columns(pl.col("s_n").cum_sum().over("feature18").alias("s_cn"), pl.col("s_w").cum_sum().over("feature18").alias("s_cw"), pl.col("t").alias("s_t"))
day0 = tr["feature1"].dt.truncate("1d").dt.epoch("ms")
def feats(df, key):
    j = df.with_columns(key.alias("k")).sort("k").join_asof(st.sort("s_t"), left_on="k", right_on="s_t", by="feature18", strategy="backward").sort("_i")
    e = [(pl.col(c) - pl.col(f"s_{c}")).alias(f"ps_d_{c}") for c in cols] + [((pl.col(c) - pl.col(f"s_{c}")) / ((pl.col("t") - pl.col("s_t")) / 3.6e6 + 1.0)).alias(f"ps_r_{c}") for c in cols]
    e += [((pl.col("t") - pl.col("s_t")) / 3.6e6).alias("ps_hours_since"), pl.col("s_cn").log1p().alias("ps_seen_n"), ((pl.col("s_cw") + 1.5) / (pl.col("s_cn") + 30)).alias("ps_rate")]
    return j.select(e).cast(pl.Float32)
A = feats(tr, day0 - 1); B = feats(te, pl.lit(int(tr["t"].max()) + 1, dtype=pl.Int64))
# user watch rate from earlier train days (time-aware), test = all train days
dnum = tr["feature1"].dt.date().to_numpy(); days = sorted(set(dnum.tolist())); y = tr["watched"].to_numpy().astype(np.float64); u = tr["feature5"]
def ust(k, yy): return pl.DataFrame({"k": k, "y": yy}).group_by("k").agg(pl.len().alias("n"), pl.col("y").sum().alias("s"))
def look(k, s, m0):
    j = pl.DataFrame({"k": k}).join(s, on="k", how="left"); n = j["n"].fill_null(0).to_numpy(); return ((j["s"].fill_null(0).to_numpy() + 10 * m0) / (n + 10)).astype(np.float32), np.log1p(n).astype(np.float32)
ur = np.full(len(u), np.nan, np.float32); un = np.zeros(len(u), np.float32)
for d in days[1:]:
    past, cur = dnum < d, dnum == d; ur[cur], un[cur] = look(u.filter(pl.Series(cur)), ust(u.filter(pl.Series(past)), y[past]), y[past].mean())
a, b = look(te["feature5"], ust(u, y), y.mean())
A = A.with_columns(pl.Series("us_rate", np.where(un > 0, ur, np.nan)), pl.Series("us_n", un)); B = B.with_columns(pl.Series("us_rate", np.where(b > 0, a, np.nan)), pl.Series("us_n", b))
print("train post-state cover", float(A["ps_hours_since"].is_not_null().mean()), "test", float(B["ps_hours_since"].is_not_null().mean()), "| user seen train", float((un > 0).mean()), "test", float((b > 0).mean()), A.shape, flush=True)
pl.concat([pl.read_ipc("work/cache/train_x2.feather"), A], how="horizontal").write_ipc("work/cache/train_x11.feather"); pl.concat([pl.read_ipc("work/cache/test_x2.feather"), B], how="horizontal").write_ipc("work/cache/test_x11.feather")
