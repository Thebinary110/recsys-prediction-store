"""NON-ELIGIBLE TRACK, fifth set: x10xr = x9xr + post-appearance deltas for a screened wider column set
(pair/item numeric columns whose next-appearance delta separates the label best on the training days before the
validation day), with lags 1, 2, 5, 10 forward, 1 and 5 backward, and per-second rates."""
import polars as pl, numpy as np, json
from sklearn.metrics import roc_auc_score
ft = json.load(open("work/cache/ftype.json")); sch = pl.read_ipc_schema("work/cache/train.feather")
cand = [c for c, t in ft.items() if t in ("cross", "item") and c in sch and sch[c] == pl.Float32]
def agg(n, cols):
    r = pl.concat([pl.read_parquet(f"data/{n}.parquet", columns=["feature18", "feature1"]), pl.read_ipc(f"work/cache/{n}.feather", columns=cols)], how="horizontal").with_row_index("_i").with_columns(pl.col("feature1").dt.epoch("ms").alias("t"))
    return r, r.group_by(["feature18", "t"]).agg([pl.col(c).mean() for c in cols]).sort(["feature18", "t"])
r, q = agg("train", cand); T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched"]); y = T["watched"].to_numpy(); pre = (T["date"] < T["date"].max()).to_numpy()
d = q.with_columns([(pl.col(c).shift(-1).over("feature18") - pl.col(c)).alias(c) for c in cand]); j = r.select("_i", "feature18", "t").join(d, on=["feature18", "t"], how="left").sort("_i")
sc = {}
for c in cand:
    v = j[c].to_numpy(); m = pre & np.isfinite(v)
    if m.sum() > 1000 and np.nanstd(v[m]) > 0: sc[c] = abs(roc_auc_score(y[m], v[m]) - 0.5)
keep = [c for c, _ in sorted(sc.items(), key=lambda kv: -kv[1])[:90]]; print("screened", len(sc), "keep", len(keep), [(c, round(sc[c], 3)) for c in keep[:12]], flush=True)
json.dump(keep, open("work/cache/xq_cols.json", "w"))
def build(n):
    r, q = agg(n, keep); dtn = {k: (pl.col("t").shift(-k).over("feature18") - pl.col("t")) for k in (1, 2, 5, 10)}; e = []
    for k in (2, 5, 10): e.append(dtn[k].alias(f"xq_dt_next{k}"))
    e.append((pl.col("t") - pl.col("t").shift(5).over("feature18")).alias("xq_dt_prev5"))
    for c in keep:
        for k in (1, 2, 5, 10):
            dv = pl.col(c).shift(-k).over("feature18") - pl.col(c)
            if k > 1: e.append(dv.alias(f"xq_dn{k}_{c}"))
            e.append((dv / (dtn[k] / 1000.0 + 1.0)).alias(f"xq_rn{k}_{c}"))
        e.append((pl.col(c) - pl.col(c).shift(5).over("feature18")).alias(f"xq_dp5_{c}"))
        if c not in json.load(open("work/cache/xq_have.json")): e += [(pl.col(c).shift(-1).over("feature18") - pl.col(c)).alias(f"xq_dn1_{c}"), (pl.col(c) - pl.col(c).shift(1).over("feature18")).alias(f"xq_dp1_{c}")]
    q = q.with_columns(e); x = r.select("_i", "feature18", "t").join(q.select(["feature18", "t"] + [c for c in q.columns if c.startswith("xq_")]), on=["feature18", "t"], how="left").sort("_i")
    x = x.select([c for c in x.columns if c.startswith("xq_")]).cast(pl.Float32); print(n, x.shape, flush=True)
    pl.concat([pl.read_ipc(f"work/cache/{n}_x9xr.feather"), x], how="horizontal").write_ipc(f"work/cache/{n}_x10xr.feather")
have = [c[len("xp_dn_"):] for c in pl.read_ipc_schema("work/cache/train_x9xr.feather") if c.startswith("xp_dn_")]; json.dump(have, open("work/cache/xq_have.json", "w"))
build("train"); build("test")
