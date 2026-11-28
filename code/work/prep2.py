"""Extra per-row features -> work/cache/{train,test}_x2.feather.
(a) dot / cosine between every pair of the 14 32-d vectors in the row (+ norms);
(b) smoothed target statistics of id columns learned from TRAIN labels: for a train row on day d only days < d are
    used (no label leakage, mimics train -> test), for test rows all train days. A lookup table = model parameter,
    applied to each row on its own (no information from other scored rows)."""
import polars as pl, numpy as np, json, itertools
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
meta = json.load(open("work/cache/meta.json")); L = meta["lists"]
TE = ["feature18", "feature23", "feature20", "feature12", "feature9", "feature7", "feature10", "feature14", "feature19", "feature11", "feature6", "feature21"]
import os; PRIOR = float(os.environ.get("PRIOR", 30)); SUF = os.environ.get("SUF", "")
def emb(df):
    E = {c: np.nan_to_num(df.select([f"{c}_{j}" for j in range(32)]).to_numpy()) for c in L}; out = {}
    nrm = {c: np.linalg.norm(E[c], axis=1) for c in L}
    for c in L: out[f"nrm_{c}"] = nrm[c].astype(np.float32)
    for a, b in itertools.combinations(L, 2):
        d = (E[a] * E[b]).sum(1); out[f"dot_{a}_{b}"] = d.astype(np.float32); out[f"cos_{a}_{b}"] = (d / (nrm[a] * nrm[b] + 1e-9)).astype(np.float32)
    return out
tr = pl.read_ipc("work/cache/train.feather"); te = pl.read_ipc("work/cache/test.feather")
raw_tr = pl.read_parquet("data/train.parquet", columns=TE); raw_te = pl.read_parquet("data/test.parquet", columns=TE)
days = sorted(tr["date"].unique().to_list()); dnum = tr["date"].to_numpy(); y = tr["watched"].to_numpy().astype(np.float64)
otr, ote = emb(tr), emb(te)
def stats(keys, yy, m0):
    d = pl.DataFrame({"k": keys, "y": yy}).drop_nulls("k").group_by("k").agg(pl.len().alias("n"), pl.col("y").sum().alias("s"))
    return d.with_columns(((pl.col("s") + PRIOR * m0) / (pl.col("n") + PRIOR)).alias("te"))
def look(keys, st):
    j = pl.DataFrame({"k": keys}).join(st, on="k", how="left"); return j["te"].to_numpy().astype(np.float32), j["n"].fill_null(0).to_numpy().astype(np.float32)
for c in TE:
    k = raw_tr[c]; t = np.full(len(k), np.nan, np.float32); n = np.zeros(len(k), np.float32)
    for d in days[1:]:
        past = dnum < np.datetime64(d); cur = dnum == np.datetime64(d)
        st = stats(k.filter(pl.Series(past)), y[past], y[past].mean()); a, b = look(k.filter(pl.Series(cur)), st); t[cur], n[cur] = a, b
    otr[f"te_{c}"] = t; otr[f"ten_{c}"] = np.log1p(n)
    st = stats(k, y, y.mean()); a, b = look(raw_te[c], st); ote[f"te_{c}"] = a; ote[f"ten_{c}"] = np.log1p(b)
    print(c, "train te cover", np.isfinite(t).mean().round(3), "test cover", np.isfinite(a).mean().round(3), flush=True)
pl.DataFrame(otr).write_ipc(f"work/cache/train_x2{SUF}.feather"); pl.DataFrame(ote).write_ipc(f"work/cache/test_x2{SUF}.feather"); print("done", len(otr))
