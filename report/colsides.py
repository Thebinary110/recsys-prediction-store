"""Which model inputs are the same for every row of a request (fetch once per request) and which change per candidate.

Run from the project root:  python report/colsides.py   -> report/data/colsides.json
Uses the rows of 28 Oct. request_id and the post id group rows for this count only; no model reads them.
"""
import json, polars as pl, numpy as np

skip = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"}
novec_drop = set(open("loop/novec_drop.txt").read().strip().split(","))
sch = pl.read_ipc_schema("work/cache/train.feather"); raw = [c for c in sch if c not in skip and c not in novec_drop]
d = pl.read_ipc("work/cache/train.feather", columns=["date"])["date"].to_numpy(); v = pl.Series(d == np.datetime64("2026-10-28"))
ids = pl.read_parquet("data/train.parquet", columns=["request_id", "feature18"]).filter(v)
multi = ids.group_by("request_id").len().filter(pl.col("len") > 1)["request_id"]; mposts = ids.group_by("feature18").len().filter(pl.col("len") > 1)["feature18"]
req_const, post_const = [], []
for i in range(0, len(raw), 60):
    cs = raw[i:i + 60]; T = pl.concat([ids, pl.read_ipc("work/cache/train.feather", columns=cs).filter(v)], how="horizontal")
    for key, keep, acc in (("request_id", multi, req_const), ("feature18", mposts, post_const)):
        g = T.filter(pl.col(key).is_in(keep.implode())).group_by(key).agg([pl.col(c).n_unique().alias(c) for c in cs])
        acc += [c for c in cs if g[c].max() == 1]
time_cols = [c for c in raw if c in ("hour", "minute")]
out = {"raw_model_columns": len(raw), "constant_within_request": len(req_const), "constant_within_post_on_the_day": len([c for c in post_const if c not in req_const]),
       "requests_with_several_rows": int(len(multi)), "posts_with_several_rows": int(len(mposts)), "time_columns": time_cols}
out["per_candidate"] = out["raw_model_columns"] - out["constant_within_request"]
json.dump(out, open("report/data/colsides.json", "w"), indent=1); print(out)
