"""Row-only feature sets for loop experiments. usage: loop/prep_feats.py <pca|hada|rowst|pvdev>
Writes work/cache/train_x2<tag>.feather (= x2 + new cols) and train_x2<tag>g.feather (= x2g + new cols, gap fold).
pca  : 8 PCA components per vector family (14 x 32 dims), fit on 25-26 Oct rows only (unsupervised).
hada : element-wise u*p (L2-normalised vectors) for the 3 user/post pairs with highest |corr(cos, watched)| on 25-26 Oct.
rowst: missing count, -1 string-code count, mean / sd / min / max of the non-vector numeric block.
pvdev: per vector, cos(row vector, id history mean) and |row - mean|; post vectors vs post (feature18) mean, user vectors vs
       user (feature5) mean; history = rows of days < D (gap 28 Oct: days 25-26); n rows in history. Day-25 rows NaN.
Test-side files are NOT built here (only if an experiment is accepted)."""
import sys, json, numpy as np, polars as pl, datetime as dt
mode = sys.argv[1]; log = lambda *a: print(dt.datetime.now().strftime("%T"), *a, flush=True)
U, PV = [26, 27, 28, 29, 30, 31, 32], [40, 41, 42, 43, 44, 45, 46]
cols = lambda v: [f"feature{v}_{j}" for j in range(32)]
dd = pl.read_ipc("work/cache/train.feather", columns=["date"])["date"]; days = sorted(dd.unique().to_list()); dnp = dd.to_numpy()
early = (dd <= dt.date(2026, 10, 26)).to_numpy()
def vec(v):
    a = np.nan_to_num(pl.read_ipc("work/cache/train.feather", columns=cols(v)).to_numpy().astype(np.float32)); return a
out = {}
if mode == "pca":
    rng = np.random.default_rng(0); idx = rng.choice(np.where(early)[0], 200000, replace=False)
    for v in U + PV:
        a = vec(v); mu = a[idx].mean(0); _, _, Vt = np.linalg.svd(a[idx] - mu, full_matrices=False)
        z = (a - mu) @ Vt[:8].T
        for k in range(8): out[f"pca{v}_{k}"] = z[:, k].astype(np.float32)
elif mode == "hada":
    y = pl.read_ipc("work/cache/train.feather", columns=["watched"])["watched"].to_numpy().astype(np.float32)
    nv = {v: (lambda a: a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-6))(vec(v)) for v in U + PV}
    sc = sorted(((abs(np.corrcoef((nv[u][early] * nv[p][early]).sum(1), y[early])[0, 1]), u, p) for u in U for p in PV), reverse=True)
    log("top pairs", [(round(c, 4), u, p) for c, u, p in sc[:5]])
    for _, u, p in sc[:3]:
        h = nv[u] * nv[p]
        for j in range(32): out[f"had{u}_{p}_{j}"] = h[:, j]
elif mode == "rowst":
    T = pl.read_ipc("work/cache/train.feather"); strs = set(json.load(open("work/cache/meta.json"))["strs"])
    vecc = {c for v in U + PV for c in cols(v)}; skip = {"watched", "date", "request_id", "id", "wday"}
    num = [c for c in T.columns if c not in vecc | skip | strs]; sc = [c for c in T.columns if c in strs]
    X = T.select(num).to_numpy().astype(np.float32); S = T.select(sc).to_numpy().astype(np.float32)
    out["rs_nan"] = (np.isnan(X).sum(1) + np.isnan(S).sum(1)).astype(np.float32); out["rs_neg1"] = (S < 0).sum(1).astype(np.float32)
    Z = (X - np.nanmean(X[early], 0)) / (np.nanstd(X[early], 0) + 1e-6)
    out["rs_mean"], out["rs_sd"] = np.nanmean(Z, 1).astype(np.float32), np.nanstd(Z, 1).astype(np.float32)
    out["rs_min"], out["rs_max"] = np.nanmin(Z, 1).astype(np.float32), np.nanmax(Z, 1).astype(np.float32)
    log("numeric cols", len(num), "string cols", len(sc))
elif mode == "pvdev":
    keys = pl.read_parquet("data/train.parquet", columns=["feature18", "feature5"])
    def build(mem_of_day):          # mem_of_day: dict day -> boolean memory mask; returns features for rows of those days
        f = {}
        for fam, vs, key in (("p", PV, "feature18"), ("u", U, "feature5")):
            k = keys[key].cast(pl.Utf8).to_numpy()
            for v in vs:
                a = vec(v); c_ = np.full(len(a), np.nan, np.float32); n_ = np.full(len(a), np.nan, np.float32); cnt = np.full(len(a), np.nan, np.float32)
                for D, mem in mem_of_day.items():
                    cur = dnp == np.datetime64(D)
                    g = pl.DataFrame({"k": k[mem], **{f"v{j}": a[mem, j] for j in range(32)}}).group_by("k").agg([pl.len().alias("n")] + [pl.col(f"v{j}").mean() for j in range(32)])
                    j_ = pl.DataFrame({"k": k[cur]}).join(g, on="k", how="left"); M = j_.select([f"v{j}" for j in range(32)]).to_numpy().astype(np.float32); r = a[cur]
                    c_[cur] = (r * M).sum(1) / (np.linalg.norm(r, axis=1) * np.linalg.norm(M, axis=1)).clip(1e-6); n_[cur] = np.linalg.norm(r - M, axis=1)
                    cnt[cur] = j_["n"].to_numpy().astype(np.float32)
                f[f"dv{fam}{v}_cos"], f[f"dv{fam}{v}_dist"] = c_, n_
            f[f"dv{fam}_n"] = cnt; log("family", fam, "done", {D: float(np.isnan(f[f'dv{fam}{vs[0]}_cos'][dnp == np.datetime64(D)]).mean()) for D in mem_of_day})
        return f
    out = build({D: dnp < np.datetime64(D) for D in days[1:]})
    g28 = build({days[3]: dnp < np.datetime64(days[2])})
base = pl.read_ipc("work/cache/train_x2.feather"); new = pl.DataFrame(out)
pl.concat([base, new], how="horizontal").write_ipc(f"work/cache/train_x2{mode}.feather")
if mode == "pvdev":
    m28 = dnp == np.datetime64(days[3]); gf = {k: v.copy() for k, v in out.items()}
    for k in gf: gf[k][m28] = g28[k][m28]
    new = pl.DataFrame(gf)
pl.concat([pl.read_ipc("work/cache/train_x2g.feather"), new], how="horizontal").write_ipc(f"work/cache/train_x2{mode}g.feather")
log(mode, "written", new.width, "new columns")
