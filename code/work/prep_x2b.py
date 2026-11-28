"""x2b = x2 with the train-frequency columns ten_* put on the same scale for train and test: log(1 + count) is replaced
by log(1 + count) - log(hours of label history behind the row) (train rows: history before the row's day; test rows: all
78 h of train). Rows with no history keep NaN. The ten_ columns are the top train-vs-test drift drivers (work/adv_val.log)."""
import polars as pl, numpy as np
raw = pl.read_parquet("data/train.parquet", columns=["feature1"])["feature1"]; t0 = raw.min(); t1 = raw.max()
day = raw.dt.truncate("1d"); hist_tr = ((day - t0).dt.total_seconds() / 3600.0).to_numpy(); hist_te = (t1 - t0).total_seconds() / 3600.0
print("history hours train (unique):", sorted(set(np.round(hist_tr, 1).tolist())), "test:", round(hist_te, 1))
for n, h in (("train", hist_tr), ("test", np.full(1, hist_te))):
    x = pl.read_ipc(f"work/cache/{n}_x2.feather"); cols = [c for c in x.columns if c.startswith("ten_")]
    hh = h if len(h) > 1 else np.full(len(x), h[0])
    x = x.with_columns([pl.Series(c, np.where(hh > 0, x[c].to_numpy() - np.log(np.maximum(hh, 1e-9)), np.nan).astype(np.float32)) for c in cols])
    x.write_ipc(f"work/cache/{n}_x2b.feather"); print(n, len(cols), "ten_ columns rescaled")
