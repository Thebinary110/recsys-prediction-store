"""Row-wise feature table (every feature comes from the row itself): numerics as float32, 32-d list columns expanded,
strings -> integer codes (vocabulary from train only; unseen/rare -> -1), time -> hour / minute-of-day / weekday.
Writes work/cache/{train,test}.feather + meta.json."""
import polars as pl, numpy as np, json, os
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
os.makedirs("work/cache", exist_ok=True)
tr = pl.read_parquet("data/train.parquet"); te = pl.read_parquet("data/test.parquet")
sch = tr.schema; strs = [c for c, t in sch.items() if t == pl.Utf8 and c not in ("request_id", "feature2", "feature4")]
lists = [c for c, t in sch.items() if isinstance(t, pl.List)]
nums = [c for c, t in sch.items() if t.is_numeric() and c not in ("watched", "feature3")]
cats = []
def build(df, vocabs):
    out = [pl.col("feature1").dt.hour().cast(pl.Int8).alias("hour"), (pl.col("feature1").dt.hour() * 60 + pl.col("feature1").dt.minute()).cast(pl.Int16).alias("minute"),
           pl.col("feature1").dt.weekday().cast(pl.Int8).alias("wday"), pl.col("feature1").dt.date().alias("date"), pl.col("request_id"), pl.col("feature3").cast(pl.Int16)]
    out += [pl.col(c).cast(pl.Float32) for c in nums]
    d = df.select(out + (["watched"] if "watched" in df.columns else ["id"]))
    for c in strs:
        d = d.with_columns(df[c].replace_strict(vocabs[c], default=-1, return_dtype=pl.Int32).alias(c))
    for c in lists:
        a = df[c].fill_null([float("nan")] * 32).list.to_array(32).to_numpy().astype(np.float32)
        d = d.with_columns([pl.Series(f"{c}_{j}", a[:, j]) for j in range(32)])
    return d
vocabs = {}
for c in strs:
    vc = tr[c].drop_nulls().value_counts().filter(pl.col("count") >= 5).sort("count", descending=True)
    vocabs[c] = {v: i for i, v in enumerate(vc[c].to_list())}
T = build(tr, vocabs); T.write_ipc("work/cache/train.feather"); print("train", T.shape, flush=True)
S = build(te, vocabs); S.write_ipc("work/cache/test.feather"); print("test", S.shape, flush=True)
info = {c: {"vocab": len(vocabs[c]), "test_seen": float((S[c] >= 0).mean()), "train_seen": float((T[c] >= 0).mean())} for c in strs}
json.dump({"strs": strs, "lists": lists, "nums": nums, "cat_info": info}, open("work/cache/meta.json", "w"), indent=1)
for c, v in info.items(): print(c, v)
