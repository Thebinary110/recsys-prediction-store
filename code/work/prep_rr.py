"""ELIGIBLE (row-only inference): cold-post RESIDUAL RETRIEVAL features rr_*.
A) Residual memory, forward-chained: for each day k (25..28) rows of day k get p = prediction of an xgb (x2 features, nn_x2 matrix) trained on
   days <= k excluding the row's user-half (2 folds by user; no day > k ever used). res = watched - p.
B) For a target row on day D the memory is built from rows of days < D only (validation/test rows never enter memory):
   post table: n, smoothed residual R = sum(res) / (n + 20), mean post vector (7 post vectors, each L2-normalised, concatenated);
   creator table (feature23) R = sum / (n + 50); category (feature21) R = sum / (n + 200).
   Row features: own-post residual + n (NaN if unseen); nearest memory posts (cosine on the ROW'S OWN post vectors, same post id excluded)
   for K in 10/25/50: similarity-weighted residual mean (w = exp(sim / 0.05)); for K=25 also max sim, effective n, neighbour rows, weighted sd;
   creator residual + n; category residual + n.
   Day sets: day-26 rows mem {25}; 27 {25,26}; 28 {25,26,27}; gap fold 28 rows mem {25,26}; test mem {25..28}. Day-25 rows: NaN.
Writes train_x2rr / test_x2rr / train_x2rrg (+ test_x2rrg symlink) feathers = x2 (x2g) + rr_* columns."""
import polars as pl, numpy as np, xgboost as xgb, torch, os, datetime as dt
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
def log(*a): print(dt.datetime.now().strftime("%F %T"), *a, flush=True)
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "feature5", "feature18", "feature23", "feature21"])
d = T["date"].to_numpy(); y = T["watched"].to_numpy().astype(np.float32); days = sorted(set(d.tolist()))
user, post, cre, cat = (T[c].fill_null(-1).to_numpy() for c in ("feature5", "feature18", "feature23", "feature21"))
S = pl.read_ipc("work/cache/test.feather", columns=["feature18", "feature23", "feature21"]); spost, scre, scat = (S[c].fill_null(-1).to_numpy() for c in ("feature18", "feature23", "feature21"))
PV = [f"feature{v}_{j}" for v in range(40, 47) for j in range(32)]
def vecs(path):
    a = np.nan_to_num(pl.read_ipc(path, columns=PV).to_numpy().astype(np.float32)).reshape(-1, 7, 32)
    a /= np.linalg.norm(a, axis=2, keepdims=True).clip(1e-6); return (a.reshape(-1, 224) / np.float32(np.sqrt(7))).astype(np.float32)
V, SV = vecs("work/cache/train.feather"), vecs("work/cache/test.feather"); log("vectors", V.shape, SV.shape)
# ---- A) forward-chained residuals
Xn = None if os.path.exists("work/cache/rr_res.npy") else np.load("work/cache/nn_x2.npz")["Xn"]; half = (np.abs(user.astype(np.int64)) * 2654435761 % 1000003) % 2; res = np.full(len(y), np.nan, np.float32)
P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", max_depth=8, eta=0.1, subsample=0.9, colsample_bytree=0.4, min_child_weight=100, reg_lambda=20, max_bin=256)
for k in (days if Xn is not None else []):
    for f in (0, 1):
        tr = np.where((d <= k) & (half != f))[0]; te = np.where((d == k) & (half == f))[0]
        b = xgb.train(P, xgb.QuantileDMatrix(Xn[tr], y[tr], max_bin=256), 400)
        res[te] = y[te] - b.predict(xgb.DMatrix(Xn[te])); del b
    m = d == k; log(f"residual day {k}: mean {res[m].mean():+.4f} (rows {m.sum()})")
if Xn is not None: del Xn; np.save("work/cache/rr_res.npy", res)
else: res = np.load("work/cache/rr_res.npy"); log("loaded cached residuals")
SUF = os.environ.get("SUF", "rr")
if os.environ.get("DEMEAN"):   # within-request demeaned residual: post vs its competitors in the same feed (cancels user / request-size level); 1-row requests dropped
    rq = pl.read_ipc("work/cache/train.feather", columns=["request_id"]).with_columns(pl.Series("r", res)).with_columns(pl.col("r").mean().over("request_id").alias("m"), pl.len().over("request_id").alias("n"))
    res = np.where(rq["n"].to_numpy() > 1, res - rq["m"].to_numpy(), np.nan).astype(np.float32); log(f"demeaned within request; residual sd {np.nanstd(res):.4f}")
# ---- B) retrieval features
dev = "cuda"
def table(keys, mem, lam):
    g = pl.DataFrame({"k": keys[mem], "r": res[mem]}).drop_nans().group_by("k").agg(pl.len().alias("n"), pl.col("r").sum().alias("s"))
    return g.with_columns((pl.col("s") / (pl.col("n") + lam)).alias("R"))
def look(g, q):
    j = pl.DataFrame({"k": q}).join(g, on="k", how="left"); return j["R"].to_numpy().astype(np.float32), j["n"].fill_null(0).to_numpy().astype(np.float32)
def feats(mem, qpost, qcre, qcat, qvec):
    out = {}; gp = table(post, mem, 20.0); out["rr_self"], out["rr_self_n"] = look(gp, qpost)
    out["rr_cre"], out["rr_cre_n"] = look(table(cre, mem, 50.0), qcre); out["rr_cat"], out["rr_cat_n"] = look(table(cat, mem, 200.0), qcat)
    mp = pl.DataFrame({"k": post[mem], **{f"v{i}": V[mem, i] for i in range(224)}}).group_by("k").agg([pl.col(f"v{i}").mean() for i in range(224)]).join(gp, on="k")
    ids = torch.from_numpy(mp["k"].to_numpy().astype(np.int64)).to(dev); M = torch.from_numpy(mp.select([f"v{i}" for i in range(224)]).to_numpy().astype(np.float32)).to(dev)
    M = M / M.norm(dim=1, keepdim=True).clamp_min(1e-6); R = torch.from_numpy(mp["R"].to_numpy().astype(np.float32)).to(dev); N = torch.from_numpy(mp["n"].to_numpy().astype(np.float32)).to(dev)
    n = len(qpost); o = {k: np.zeros(n, np.float32) for k in ("rr_knn10", "rr_knn25", "rr_knn50", "rr_maxsim", "rr_neff", "rr_nrows", "rr_sd")}
    for i in range(0, n, 16384):
        q = torch.from_numpy(qvec[i:i + 16384]).to(dev); q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-6); qp = torch.from_numpy(qpost[i:i + 16384].astype(np.int64)).to(dev)
        s, ix = (q @ M.t()).topk(51, dim=1); s = s.masked_fill(ids[ix] == qp[:, None], -2.0); s, o2 = s.sort(dim=1, descending=True); ix = ix.gather(1, o2)[:, :50]; s = s[:, :50]
        r, nn = R[ix], N[ix]; w = torch.exp((s - s[:, :1]) / 0.05)
        for K in (10, 25, 50): o[f"rr_knn{K}"][i:i + 16384] = ((w[:, :K] * r[:, :K]).sum(1) / w[:, :K].sum(1)).cpu().numpy()
        w25, r25 = w[:, :25], r[:, :25]; mu = (w25 * r25).sum(1, keepdim=True) / w25.sum(1, keepdim=True)
        o["rr_maxsim"][i:i + 16384] = s[:, 0].cpu().numpy(); o["rr_neff"][i:i + 16384] = (w25.sum(1) ** 2 / (w25 ** 2).sum(1)).cpu().numpy()
        o["rr_nrows"][i:i + 16384] = nn[:, :25].sum(1).cpu().numpy(); o["rr_sd"][i:i + 16384] = ((w25 * (r25 - mu) ** 2).sum(1) / w25.sum(1)).sqrt().cpu().numpy()
    out.update(o); return out
cols = None; tr_f = {}; g28 = None
for D in days:
    cur = d == D
    if D == days[0]: continue
    f = feats(d < D, post[cur], cre[cur], cat[cur], V[cur]); cols = list(f)
    for k, v in f.items(): tr_f.setdefault(k, np.full(len(y), np.nan, np.float32))[cur] = v
    log(f"day {D}: memory days < {D}; unseen-post rows {np.isnan(f['rr_self']).mean():.3f}; corr(rr_knn25, y) {np.corrcoef(f['rr_knn25'], y[cur])[0, 1]:+.4f}")
    if D == days[-1]: g28 = feats(d < days[2], post[cur], cre[cur], cat[cur], V[cur]); log("gap-fold 28 Oct features (memory 25-26)")
te = feats(np.ones(len(y), bool), spost, scre, scat, SV); log("test features (memory 25-28)")
pl.concat([pl.read_ipc("work/cache/train_x2.feather"), pl.DataFrame(tr_f)], how="horizontal").write_ipc(f"work/cache/train_x2{SUF}.feather")
pl.concat([pl.read_ipc("work/cache/test_x2.feather"), pl.DataFrame(te)], how="horizontal").write_ipc(f"work/cache/test_x2{SUF}.feather")
gf = {k: v.copy() for k, v in tr_f.items()}; m28 = d == days[-1]
for k in cols: gf[k][m28] = g28[k]
pl.concat([pl.read_ipc("work/cache/train_x2g.feather"), pl.DataFrame(gf)], how="horizontal").write_ipc(f"work/cache/train_x2{SUF}g.feather")
if not os.path.exists(f"work/cache/test_x2{SUF}g.feather"): os.symlink(f"test_x2{SUF}.feather", f"work/cache/test_x2{SUF}g.feather")
log("written train_x2rr / test_x2rr / train_x2rrg")
