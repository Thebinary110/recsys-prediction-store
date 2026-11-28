"""NON-ELIGIBLE TRACK: request-level re-ranker. Each row is encoded by an MLP (row features + cross-row count features),
then a Transformer encoder attends across the rows of the same request (listwise context) and emits one logit per row.
Usage: train_rerank.py <name> [full]; env EPOCHS, D, LAYERS, DROPOUT, SEED."""
import polars as pl, numpy as np, torch, torch.nn as nn, json, sys, os, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; full = len(sys.argv) > 2; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
EP = int(os.environ.get("EPOCHS", 4)); D = int(os.environ.get("D", 256)); NL = int(os.environ.get("LAYERS", 2)); DO = float(os.environ.get("DROPOUT", 0.3)); SEED = int(os.environ.get("SEED", 0)); LW = float(os.environ.get("LW", 0))
torch.manual_seed(SEED); np.random.seed(SEED); dev = "cuda"
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
z = np.load("work/cache/nn_x2.npz"); Xn, Sn = z["Xn"], z["Sn"]
def xr(n):
    d = pl.read_ipc(f"work/cache/{n}_{os.environ.get('XR', 'x6xr')}.feather"); c = [k for k in d.columns if k.startswith(("xr_", "xs_", "xu_", "xp_", "xq_"))]; a = d.select(c).to_numpy().astype(np.float32); return np.sign(a) * np.log1p(np.abs(a))
A, B = xr("train"), xr("test")
if os.environ.get("QT"):                                   # rank-gauss per column (quantiles from train), robust to heavy tails
    from scipy.special import ndtri
    q = np.linspace(0.001, 0.999, 201); Qs = np.nanquantile(A[np.random.RandomState(0).choice(len(A), 300000, replace=False)], q, axis=0)
    def rg(M):
        O = np.zeros(M.shape, np.float32)
        for j in range(M.shape[1]):
            v = M[:, j]; f = np.isfinite(v); qj, idx = np.unique(Qs[:, j], return_index=True)
            O[f, j] = ndtri(np.clip(np.interp(v[f], qj, q[idx]), 0.001, 0.999)) if len(qj) > 1 else 0.0
        return O
    A, B = rg(A), rg(B)
else:
    mu, sd = np.nanmean(A, 0), np.nanstd(A, 0) + 1e-6
    A = np.clip(np.nan_to_num((A - mu) / sd), -6, 6); B = np.clip(np.nan_to_num((B - mu) / sd), -6, 6)
Xn = np.hstack([Xn, A]); Sn = np.hstack([Sn, B]); del A, B
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); S = pl.read_ipc("work/cache/test.feather", columns=["id", "request_id"])
y = T["watched"].to_numpy().astype(np.float32); dd = T["date"].to_numpy(); vd = np.datetime64(os.environ["VALDAY"]) if os.environ.get("VALDAY") else dd.max(); va = dd == vd; fut = dd > vd   # rows after the validation day are never used
def groups(req, L, t=None):
    """rows of one key (request or user) -> windows of up to L rows in time order; long keys are split into several
    windows so every row is covered."""
    code = req.cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    order = np.lexsort((t, code)) if t is not None else np.argsort(code, kind="stable"); cs = code[order]
    start = np.r_[0, np.flatnonzero(np.diff(cs)) + 1]; n = np.diff(np.r_[start, len(cs)]); pos = np.arange(len(cs)) - np.repeat(start, n)
    win = np.repeat(np.arange(len(start)), n) * 100000 + pos // L; wu, wid = np.unique(win, return_inverse=True)
    G = np.full((len(wu), L), -1, np.int64); G[wid, pos % L] = order; return G
GK = os.environ.get("GROUP", "request_id"); L = int(os.environ.get("L", 32))
if GK != "request_id":
    T = T.with_columns(pl.read_parquet("data/train.parquet", columns=[GK])[GK]); S = S.with_columns(pl.read_parquet("data/test.parquet", columns=[GK])[GK])
ttr = pl.read_parquet("data/train.parquet", columns=["feature1"])["feature1"].dt.epoch("ms").to_numpy(); tte = pl.read_parquet("data/test.parquet", columns=["feature1"])["feature1"].dt.epoch("ms").to_numpy()
ktr = (T[GK].cast(pl.Utf8) + "|" + pl.Series(va.astype(np.int8)).cast(pl.Utf8)) if GK != "request_id" else T[GK]   # user windows never mix validation-day and earlier rows
Gtr = groups(ktr, L, ttr); Gte = groups(S[GK], L, tte)
gva = va[Gtr[:, 0]]; gfut = fut[Gtr[:, 0]]; log(f"dims {Xn.shape[1]} requests train {len(Gtr)} (val {gva.sum()}) test {len(Gte)}; rows covered train {(Gtr >= 0).sum()}/{len(y)} test {(Gte >= 0).sum()}/{len(Sn)}")
class Net(nn.Module):
    def __init__(s, d_in):
        super().__init__()
        s.bn = nn.BatchNorm1d(d_in); s.enc = nn.Sequential(nn.Linear(d_in, 1024), nn.SiLU(), nn.Dropout(DO), nn.Linear(1024, D), nn.SiLU(), nn.Dropout(DO))
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 2 * D, DO, batch_first=True, norm_first=True), NL, enable_nested_tensor=False)
        s.cnt = nn.Embedding(L + 1, D); s.head = nn.Sequential(nn.Linear(2 * D, D), nn.SiLU(), nn.Dropout(DO), nn.Linear(D, 1))
    def forward(s, x, m):                      # x (B, L, d_in), m (B, L) True = real row
        b, l, _ = x.shape; h = s.enc(s.bn(x.reshape(b * l, -1))).reshape(b, l, -1); c = s.tr(h + s.cnt(m.sum(1))[:, None, :], src_key_padding_mask=~m)
        return s.head(torch.cat([h, c], 2)).squeeze(2)
def run(net, X, G, bs=1024):
    net.eval(); o = np.zeros(len(X), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(G), bs):
            g = torch.from_numpy(G[i:i + bs]).to(dev); m = g >= 0; p = torch.sigmoid(net(X[g.clamp(min=0)], m).float()); o[g[m].cpu().numpy()] = p[m].cpu().numpy()
    return o
def fit(G, epochs, Gval=None):
    net = Net(Xn.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3); bs = 512; steps = epochs * (len(G) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1); X = torch.from_numpy(Xn).to(dev); yt = torch.from_numpy(y).to(dev); Gt = torch.from_numpy(G).to(dev); hist = []
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Gt), device=dev)
        for i in range(0, len(perm) - bs + 1, bs):
            g = Gt[perm[i:i + bs]]; m = g >= 0; gi = g.clamp(min=0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(X[gi], m)
            loss = nn.functional.binary_cross_entropy_with_logits(o.float()[m], yt[gi][m])
            if LW:                               # listwise term (JRC-style): softmax over the rows of a request vs its watched rows
                yy = yt[gi] * m; has = yy.sum(1) > 0; ls = torch.log_softmax(o.float().masked_fill(~m, -1e4), 1); loss = loss + LW * (-(ls * yy).sum(1)[has] / yy.sum(1)[has]).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        if Gval is not None:
            p = run(net, X, Gval); rows = Gval[Gval >= 0]; a = roc_auc_score(y[rows], p[rows]); hist.append(a); log(f"ep {ep + 1}/{epochs} val AUC {a:.5f}")
    return net, X, hist
net, X, hist = fit(Gtr[~gva & ~gfut], EP, Gtr[gva]); p = run(net, X, Gtr[gva]); vi = np.where(va)[0]; np.save(f"{out}/val_pred.npy", p[vi]); log(f"VAL AUC {roc_auc_score(y[vi], p[vi]):.5f} (all val rows, uncovered = 0)")
if full:
    del net, X; torch.cuda.empty_cache(); net, X, _ = fit(Gtr, EP); del X; torch.cuda.empty_cache()
    ps = run(net, torch.from_numpy(Sn).to(dev), Gte); np.save(f"{out}/test_pred.npy", ps); pl.DataFrame({"id": S["id"], "watched": ps}).write_csv(f"subs/{name}.csv"); log(f"wrote subs/{name}.csv mean {ps.mean():.4f}")
