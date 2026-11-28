"""ELIGIBLE feature from Chronos-2 (amazon/chronos-2, Apache-2.0): per post, hourly impressions and watches from TRAIN
labels form a 2-target series; Chronos-2 forecasts the following hours; the row feature is the forecast watch rate and
forecast traffic for the row's post and hour. Rolling cutoffs, so every row's feature uses only hours before its day:
  rows of 26 Oct <- history before 26 Oct 00:00;  27 Oct <- before 27 Oct;  28 Oct (validation day) <- before 28 Oct;
  test rows <- all train hours (before 28 Oct 18:00).
Train labels only; the test file supplies only (post, hour) keys for the lookup. -> work/cache/{train,test}_x14.feather"""
import polars as pl, numpy as np, pandas as pd, torch, sys, datetime as dt
from chronos import Chronos2Pipeline
MIN_IMP, PRIOR = int(sys.argv[1]) if len(sys.argv) > 1 else 20, 20.0
tr = pl.read_parquet("data/train.parquet", columns=["feature18", "feature1", "watched"]).with_columns(pl.col("feature1").dt.truncate("1h").alias("h"))
te = pl.read_parquet("data/test.parquet", columns=["feature18", "feature1"]).with_columns(pl.col("feature1").dt.truncate("1h").alias("h"))
t0 = tr["h"].min(); m0 = float(tr["watched"].mean())
pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda" if torch.cuda.is_available() else "cpu")
def forecast(cut, horizon):
    hist = tr.filter(pl.col("h") < cut); g = hist.group_by(["feature18", "h"]).agg(pl.len().alias("imp"), pl.col("watched").sum().alias("w"))
    keep = g.group_by("feature18").agg(pl.col("imp").sum().alias("n")).filter(pl.col("n") >= MIN_IMP)["feature18"]
    hours = pl.datetime_range(t0, cut - dt.timedelta(hours=1), "1h", eager=True, time_unit="ms").alias("h")
    grid = pl.DataFrame({"feature18": keep}).join(pl.DataFrame(hours), how="cross").join(g, on=["feature18", "h"], how="left").fill_null(0)
    df = grid.rename({"feature18": "item_id", "h": "timestamp"}).with_columns(pl.col("imp").cast(pl.Float32), pl.col("w").cast(pl.Float32)).to_pandas()
    if len(hours) < 6:
        return None
    p = pipe.predict_df(df, target=["imp", "w"], prediction_length=horizon, quantile_levels=[0.5], batch_size=256, freq="h")
    p = pl.from_pandas(p.reset_index(drop=True))
    col = "predictions" if "predictions" in p.columns else "0.5"
    p = p.pivot(on="target_name", index=["item_id", "timestamp"], values=col).rename({"item_id": "feature18", "timestamp": "h"})
    p = p.with_columns(pl.col("imp").clip(lower_bound=0), pl.col("w").clip(lower_bound=0))
    print(f"cut {cut} history {len(hours)} h, posts {len(keep)}, horizon {horizon} h, forecast rows {len(p)}", flush=True)
    return p.with_columns(((pl.col("w") + PRIOR * m0) / (pl.col("imp") + PRIOR)).alias("cf_rate"), pl.col("imp").log1p().alias("cf_imp")).select("feature18", "h", "cf_rate", "cf_imp")
def attach(rows, fc):
    if fc is None:
        return rows.with_columns(pl.lit(None, pl.Float32).alias("cf_rate"), pl.lit(None, pl.Float32).alias("cf_imp"))
    return rows.join(fc.with_columns(pl.col("h").cast(rows["h"].dtype)), on=["feature18", "h"], how="left")
tr = tr.with_row_index("_i"); day = tr["feature1"].dt.date(); parts = []
for d in sorted(day.unique().to_list()):
    cut = dt.datetime.combine(d, dt.time()); rows = tr.filter(day == d)
    parts.append(attach(rows, forecast(cut, 24) if cut > t0 else None))
A = pl.concat(parts).sort("_i").select(pl.col("cf_rate").cast(pl.Float32), pl.col("cf_imp").cast(pl.Float32))
cut = tr["h"].max() + dt.timedelta(hours=1); horizon = int((te["h"].max() - cut).total_seconds() // 3600) + 1
B = attach(te.with_row_index("_i"), forecast(cut, horizon)).sort("_i").select(pl.col("cf_rate").cast(pl.Float32), pl.col("cf_imp").cast(pl.Float32))
print("coverage train", float(A["cf_rate"].is_not_null().mean()), "test", float(B["cf_rate"].is_not_null().mean()), flush=True)
pl.concat([pl.read_ipc("work/cache/train_x2.feather"), A], how="horizontal").write_ipc("work/cache/train_x14.feather")
pl.concat([pl.read_ipc("work/cache/test_x2.feather"), B], how="horizontal").write_ipc("work/cache/test_x14.feather")
