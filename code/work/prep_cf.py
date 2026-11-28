"""ELIGIBLE: collaborative-filtering features x16 = x2 + cf_post, cf_creator, cf_sum.
Model (per cut-off): logit = u(x) . E_post[p] + b_post[p] + u2(x) . E_creator[c] + b_creator[c] + b0, trained with BCE on
impressions (watched label). u, u2 = MLP towers on the row's own 7 user vectors (feature26-32, 224 dims), so unseen users are
scored from their vectors; E_post / E_creator = learned id embeddings (raw feature18 / feature23, ids with >= 3 rows).
Time-aware like te_*: a train row on day D is scored by a model trained on days < D only (25 Oct rows: NaN); test rows by a
model trained on all training days. Unseen post / creator -> NaN. Each row needs only itself + the learned tables."""
import polars as pl, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, datetime as dt
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
torch.manual_seed(0); np.random.seed(0); dev = "cuda"; DIM, EP, BS = 32, 4, 8192
U = [f"feature{i}_{j}" for i in range(26, 33) for j in range(32)]
def log(*a): print(dt.datetime.now().strftime("%F %T"), *a, flush=True)
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched"] + U); S = pl.read_ipc("work/cache/test.feather", columns=U)
Rt = pl.read_parquet("data/train.parquet", columns=["feature18", "feature23"]); Rs = pl.read_parquet("data/test.parquet", columns=["feature18", "feature23"])
d = T["date"].to_numpy(); y = T["watched"].to_numpy().astype(np.float32)
Xu = np.nan_to_num(T.select(U).to_numpy().astype(np.float32)); Su = np.nan_to_num(S.select(U).to_numpy().astype(np.float32)); del T, S
class CF(nn.Module):
    def __init__(s, npost, ncre):
        super().__init__()
        tower = lambda: nn.Sequential(nn.Linear(224, 256), nn.SiLU(), nn.Dropout(0.1), nn.Linear(256, DIM))
        s.u, s.u2 = tower(), tower(); s.ep, s.ec = nn.Embedding(npost + 1, DIM), nn.Embedding(ncre + 1, DIM); s.bp, s.bc = nn.Embedding(npost + 1, 1), nn.Embedding(ncre + 1, 1); s.b0 = nn.Parameter(torch.tensor(-3.0))
        for e in (s.ep, s.ec): nn.init.normal_(e.weight, std=0.05)
        for e in (s.bp, s.bc): nn.init.zeros_(e.weight)
    def parts(s, x, p, c):
        return (s.u(x) * s.ep(p)).sum(1) + s.bp(p).squeeze(1), (s.u2(x) * s.ec(c)).sum(1) + s.bc(c).squeeze(1)
def code(train_keys, query_keys):                       # ids with >= 3 training rows -> 1..n; everything else -> 0
    vc = train_keys.drop_nulls().value_counts().filter(pl.col("count") >= 3); k = vc.columns[0]; m = vc.select(pl.col(k).alias("k")).with_row_index("i", offset=1)
    f = lambda q: pl.DataFrame({"k": q}).join(m, on="k", how="left")["i"].fill_null(0).to_numpy().astype(np.int64)
    return len(m), f(train_keys), [f(q) for q in query_keys]
def fit_score(fit_mask, queries):                       # queries: list of (user-vector array, raw post series, raw creator series)
    npost, ptr, pq = code(Rt["feature18"].filter(pl.Series(fit_mask)), [q[1] for q in queries]); ncre, ctr, cq = code(Rt["feature23"].filter(pl.Series(fit_mask)), [q[2] for q in queries])
    net = CF(npost, ncre).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-5)
    X = torch.from_numpy(Xu[fit_mask]).to(dev); Pt, Ct, Y = torch.from_numpy(ptr).to(dev), torch.from_numpy(ctr).to(dev), torch.from_numpy(y[fit_mask]).to(dev); n = len(Y)
    for ep in range(EP):
        net.train(); perm = torch.randperm(n, device=dev); tl = 0.0
        for i in range(0, n - BS + 1, BS):
            b = perm[i:i + BS]; a, c = net.parts(X[b], Pt[b], Ct[b]); loss = F.binary_cross_entropy_with_logits(a + c + net.b0, Y[b]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl += loss.item()
        log(f"  fit rows {n} posts {npost} creators {ncre} ep {ep + 1}/{EP} loss {tl / max(1, n // BS):.4f}")
    net.eval(); outs = []
    with torch.no_grad():
        for (xq, _, _), p, c in zip(queries, pq, cq):
            A, C = [], []
            for i in range(0, len(xq), 65536):
                a, cc = net.parts(torch.from_numpy(xq[i:i + 65536]).to(dev), torch.from_numpy(p[i:i + 65536]).to(dev), torch.from_numpy(c[i:i + 65536]).to(dev)); A.append(a.cpu().numpy()); C.append(cc.cpu().numpy())
            a, cc = np.concatenate(A), np.concatenate(C); a[p == 0] = np.nan; cc[c == 0] = np.nan; outs.append((a, cc))
    return outs
tr = {k: np.full(len(y), np.nan, np.float32) for k in ("cf_post", "cf_creator")}
for D in sorted(set(d.tolist()))[1:]:
    fit, cur = d < D, d == D; log(f"day {D}: model on days before it")
    (a, c), = fit_score(fit, [(Xu[cur], Rt["feature18"].filter(pl.Series(cur)), Rt["feature23"].filter(pl.Series(cur)))])
    tr["cf_post"][cur], tr["cf_creator"][cur] = a, c
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(a); log(f"  day {D}: cf_post coverage {ok.mean():.3f}, AUC on covered rows {roc_auc_score(y[cur][ok], a[ok]):.4f}; cf_creator coverage {np.isfinite(c).mean():.3f}")
log("test: model on all training days"); (a, c), = fit_score(np.ones(len(y), bool), [(Su, Rs["feature18"], Rs["feature23"])])
te = {"cf_post": a.astype(np.float32), "cf_creator": c.astype(np.float32)}; log(f"  test cf_post coverage {np.isfinite(a).mean():.3f}, cf_creator {np.isfinite(c).mean():.3f}")
for n, o in (("train", tr), ("test", te)):
    o["cf_sum"] = (np.nan_to_num(o["cf_post"]) + np.nan_to_num(o["cf_creator"])).astype(np.float32)
    pl.concat([pl.read_ipc(f"work/cache/{n}_x2.feather"), pl.DataFrame(o)], how="horizontal").write_ipc(f"work/cache/{n}_x16.feather"); log(n, "x16 written")
