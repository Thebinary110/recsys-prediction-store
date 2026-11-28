"""x4 = x2 + time-aware target statistics of id PAIRS and train-frequency (log count) of ids. Same no-leak scheme as prep2."""
import polars as pl, numpy as np, itertools
A = ["feature20", "feature12", "feature9", "feature7", "feature10", "feature23", "feature18", "feature14", "feature11", "feature6", "feature13", "feature22", "feature3", "feature19"]
PAIRS = [p for p in itertools.combinations(A, 2)]; PRIOR = 30.0
tr = pl.read_parquet("data/train.parquet", columns=A + ["feature1", "watched"]); te = pl.read_parquet("data/test.parquet", columns=A)
dnum = tr["feature1"].dt.date().to_numpy(); days = sorted(set(dnum.tolist())); y = tr["watched"].to_numpy().astype(np.float64)
def key(df, a, b): return (df[a].cast(pl.Utf8).fill_null("~") + "|" + df[b].cast(pl.Utf8).fill_null("~")).hash(seed=1)
def stats(k, yy, m0):
    d = pl.DataFrame({"k": k, "y": yy}).group_by("k").agg(pl.len().alias("n"), pl.col("y").sum().alias("s"))
    return d.with_columns(((pl.col("s") + PRIOR * m0) / (pl.col("n") + PRIOR)).alias("te")).select("k", "te", "n")
def look(k, st):
    j = pl.DataFrame({"k": k}).join(st, on="k", how="left"); return j["te"].to_numpy().astype(np.float32), np.log1p(j["n"].fill_null(0).to_numpy()).astype(np.float32)
otr, ote = {}, {}
for a, b in PAIRS:
    k, kt = key(tr, a, b), key(te, a, b); t = np.full(len(k), np.nan, np.float32); n = np.zeros(len(k), np.float32)
    for d in days[1:]:
        past, cur = dnum < d, dnum == d
        t[cur], n[cur] = look(k.filter(pl.Series(cur)), stats(k.filter(pl.Series(past)), y[past], y[past].mean()))
    otr[f"te2_{a}_{b}"], otr[f"te2n_{a}_{b}"] = t, n; ote[f"te2_{a}_{b}"], ote[f"te2n_{a}_{b}"] = look(kt, stats(k, y, y.mean()))
print("pairs", len(PAIRS), flush=True)
pl.concat([pl.read_ipc("work/cache/train_x2.feather"), pl.DataFrame(otr)], how="horizontal").write_ipc("work/cache/train_x4.feather")
pl.concat([pl.read_ipc("work/cache/test_x2.feather"), pl.DataFrame(ote)], how="horizontal").write_ipc("work/cache/test_x4.feather"); print("done")
