"""ELIGIBLE features x15 = x2 without the drifting ten_* counts, plus
(A) vector interactions between the 7 user vectors (feature26-32) and the 7 post vectors (feature40-46): per pair the
    std / max / min of the element-wise product and the mean |u - v|; for the 5 strongest matched pairs all 32
    element-wise products;
(B) semantic cohorts: MiniBatchKMeans (k=100) per vector, fitted on vectors only (no labels); time-aware smoothed watch
    rate of every cluster id and of user-cluster x post-cluster for the 5 strongest pairs (a train row on day d uses
    only labels of days < d; test rows use all training days). Rates only, no counts.
Every feature comes from the row itself plus lookup tables learned from training labels."""
import polars as pl, numpy as np, json
from sklearn.cluster import MiniBatchKMeans
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
U = [f"feature{i}" for i in range(26, 33)]; P = [f"feature{i}" for i in range(40, 47)]
TOP = [("feature30", "feature46"), ("feature32", "feature43"), ("feature31", "feature44"), ("feature27", "feature42"), ("feature26", "feature41")]
PRIOR, KC = 30.0, 100
def vecs(n):
    df = pl.read_ipc(f"work/cache/{n}.feather", columns=[f"{c}_{j}" for c in U + P for j in range(32)])
    return {c: np.nan_to_num(df.select([f"{c}_{j}" for j in range(32)]).to_numpy().astype(np.float32)) for c in U + P}
Vtr, Vte = vecs("train"), vecs("test")
def inter(V):
    o = {}
    for u in U:
        for p in P:
            h = V[u] * V[p]; o[f"vi_std_{u}_{p}"] = h.std(1); o[f"vi_max_{u}_{p}"] = h.max(1); o[f"vi_min_{u}_{p}"] = h.min(1); o[f"vi_l1_{u}_{p}"] = np.abs(V[u] - V[p]).mean(1)
    for u, p in TOP:
        h = V[u] * V[p]
        for j in range(32): o[f"vh_{u}_{p}_{j}"] = h[:, j]
    return {k: v.astype(np.float32) for k, v in o.items()}
Atr, Ate = inter(Vtr), inter(Vte); print("interaction features", len(Atr), flush=True)
rs = np.random.RandomState(0); samp = rs.choice(len(Vtr[U[0]]), 300000, replace=False); Ctr, Cte = {}, {}
for c in U + P:
    km = MiniBatchKMeans(KC, random_state=0, batch_size=8192, n_init=3).fit(Vtr[c][samp]); Ctr[c] = km.predict(Vtr[c]); Cte[c] = km.predict(Vte[c])
for u, p in TOP: Ctr[f"{u}x{p}"] = Ctr[u] * KC + Ctr[p]; Cte[f"{u}x{p}"] = Cte[u] * KC + Cte[p]
print("clusters done", flush=True)
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched"]); dnum = T["date"].to_numpy(); y = T["watched"].to_numpy().astype(np.float64); days = sorted(set(dnum.tolist()))
def rate(ktr_sub, ysub, m0, kq):
    s = pl.DataFrame({"k": ktr_sub, "y": ysub}).group_by("k").agg(pl.len().alias("n"), pl.col("y").sum().alias("s"))
    j = pl.DataFrame({"k": kq}).join(s, on="k", how="left"); return ((j["s"].fill_null(0).to_numpy() + PRIOR * m0) / (j["n"].fill_null(0).to_numpy() + PRIOR)).astype(np.float32)
Btr, Bte = {}, {}
for c, k in Ctr.items():
    t = np.full(len(k), np.nan, np.float32)
    for d in days[1:]:
        past, cur = dnum < d, dnum == d; t[cur] = rate(k[past], y[past], y[past].mean(), k[cur])
    Btr[f"sc_{c}"] = t; Bte[f"sc_{c}"] = rate(k, y, y.mean(), Cte[c])
print("cohort rates", len(Btr), flush=True)
for n, A, B in (("train", Atr, Btr), ("test", Ate, Bte)):
    x2 = pl.read_ipc(f"work/cache/{n}_x2.feather"); x2 = x2.select([c for c in x2.columns if not c.startswith("ten_")])
    pl.concat([x2, pl.DataFrame(A), pl.DataFrame(B)], how="horizontal").write_ipc(f"work/cache/{n}_x15.feather"); print(n, "written", flush=True)
