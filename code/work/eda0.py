"""Schema pass: columns, dtypes, row counts, label rate, nulls, cardinalities, train/test overlap of id-like columns."""
import pyarrow.parquet as pq, pandas as pd, numpy as np, sys
for n in ("train", "test"):
    f = pq.ParquetFile(f"data/{n}.parquet"); print(n, "rows", f.metadata.num_rows, "row groups", f.metadata.num_row_groups, "cols", f.metadata.num_columns)
    if n == "train": print(f.schema_arrow)
tr = pq.ParquetFile("data/train.parquet").read_row_group(0).to_pandas(); te = pq.ParquetFile("data/test.parquet").read_row_group(0).to_pandas()
print("train-only cols", sorted(set(tr) - set(te)), "test-only", sorted(set(te) - set(tr)))
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
d = pd.DataFrame({"dtype": tr.dtypes.astype(str), "null": tr.isna().mean().round(3), "nuniq": tr.nunique(), "ex": tr.iloc[0].astype(str).str[:40]})
print(d); print("watched rate (group 0)", tr.watched.mean()); print(tr.head(3).T.to_string()[:6000])
