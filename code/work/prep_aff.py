"""ELIGIBLE: user -> content-group affinity features x18 = x2 + aff_*.
Content groups of the row's post: G1 = feature21 (item column, 42 values, null = own group), G2 = k-means(50) on post vector
feature40, G3 = k-means(50) on post vector feature46 (unsupervised, fitted on a training sample).
For each grouping: two softmax-regression models on the row's 7 user vectors (224 dims): Pw(g | user) trained on WATCHED training
rows (what this kind of user watches), Pe(g | user) trained on all impressions (what this kind of user is shown).
aff = log Pw(row's group | u) - log Pe(row's group | u): does this kind of user over- or under-watch this kind of content.
Also aff_w = log Pw. Time-aware like te_*: rows on day D use models fitted on days < D (25 Oct rows NaN); test rows use all days.
Each row needs only itself and the fitted models."""
import polars as pl, numpy as np, torch, torch.nn.functional as F, datetime as dt
from sklearn.cluster import MiniBatchKMeans
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
torch.manual_seed(0); np.random.seed(0)
def log(*a): print(dt.datetime.now().strftime("%F %T"), *a, flush=True)
UC = [f"feature{i}_{j}" for i in range(26, 33) for j in range(32)]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched"] + UC + [f"feature40_{j}" for j in range(32)] + [f"feature46_{j}" for j in range(32)])
S = pl.read_ipc("work/cache/test.feather", columns=UC + [f"feature40_{j}" for j in range(32)] + [f"feature46_{j}" for j in range(32)])
d = T["date"].to_numpy(); y = T["watched"].to_numpy()
U = np.nan_to_num(T.select(UC).to_numpy().astype(np.float32)); Us = np.nan_to_num(S.select(UC).to_numpy().astype(np.float32))
mu, sd = U.mean(0), U.std(0) + 1e-6; U = (U - mu) / sd; Us = (Us - mu) / sd
def vec(F_, c): return np.nan_to_num(F_.select([f"{c}_{j}" for j in range(32)]).to_numpy().astype(np.float32))
rs = np.random.RandomState(0); samp = rs.choice(len(T), 300000, replace=False); G, Gs = {}, {}
for c in ("feature40", "feature46"):
    km = MiniBatchKMeans(50, random_state=0, n_init=3).fit(vec(T, c)[samp]); G[c] = km.predict(vec(T, c)).astype(np.int64); Gs[c] = km.predict(vec(S, c)).astype(np.int64)
r21 = pl.read_parquet("data/train.parquet", columns=["feature21"])["feature21"]; s21 = pl.read_parquet("data/test.parquet", columns=["feature21"])["feature21"]
voc = {v: i + 1 for i, v in enumerate(r21.drop_nulls().value_counts().sort("count", descending=True)["feature21"].to_list())}
G["feature21"] = r21.replace_strict(voc, default=0, return_dtype=pl.Int64).to_numpy(); Gs["feature21"] = s21.replace_strict(voc, default=0, return_dtype=pl.Int64).to_numpy()
del T, S
def softreg(X, g, K, n_max=300000, ep=6):
    if len(X) > n_max: k = np.random.RandomState(1).choice(len(X), n_max, replace=False); X, g = X[k], g[k]
    W = torch.zeros(X.shape[1], K, requires_grad=True); b = torch.zeros(K, requires_grad=True); opt = torch.optim.Adam([W, b], lr=1e-2)
    Xt, gt = torch.from_numpy(X), torch.from_numpy(g)
    for _ in range(ep):
        for i in torch.randperm(len(Xt)).split(8192):
            loss = F.cross_entropy(Xt[i] @ W + b, gt[i]) + 1e-4 * (W ** 2).sum(); opt.zero_grad(); loss.backward(); opt.step()
    return lambda Q: torch.log_softmax(torch.from_numpy(Q) @ W.detach() + b.detach(), 1).numpy()
def feats(fit, Xq, gq):
    out = {}
    for name, g in G.items():
        K = int(max(g.max(), Gs[name].max())) + 1; pw = softreg(U[fit & (y == 1)], g[fit & (y == 1)], K); pe = softreg(U[fit], g[fit], K)
        lw, le = pw(Xq)[np.arange(len(gq[name])), gq[name]], pe(Xq)[np.arange(len(gq[name])), gq[name]]
        out[f"aff_{name}"] = (lw - le).astype(np.float32); out[f"affw_{name}"] = lw.astype(np.float32)
    return out
tr = {}
for D in sorted(set(d.tolist()))[1:]:
    fit, cur = d < D, d == D; o = feats(fit, U[cur], {k: v[cur] for k, v in G.items()})
    for k, v in o.items(): tr.setdefault(k, np.full(len(y), np.nan, np.float32))[cur] = v
    from sklearn.metrics import roc_auc_score
    log(f"day {D}: " + "  ".join(f"{k} AUC {roc_auc_score(y[cur], v):.4f}" for k, v in o.items()))
te = feats(np.ones(len(y), bool), Us, Gs); log("test features done")
for n, o in (("train", tr), ("test", te)):
    pl.concat([pl.read_ipc(f"work/cache/{n}_x2.feather"), pl.DataFrame(o)], how="horizontal").write_ipc(f"work/cache/{n}_x18.feather"); log(n, "x18 written")
