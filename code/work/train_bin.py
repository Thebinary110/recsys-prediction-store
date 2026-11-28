"""ELIGIBLE: Bilinear Interaction Network on the 14 supplied vectors (7 user: feature26-32, 7 post: feature40-46, 32-d each).
Beyond the 91 fixed dot / cosine scores: each vector gets its own learned projection (32 -> D, LayerNorm); every user-post
pair (i, j) gets a learned low-rank bilinear interaction h_ij = (A_ij u_i) * (B_ij v_j) (D-dim, per-pair matrices), plus the
user-user and post-post pairs' element-wise products; a field-attention pooling + the projected vectors + missing flags feed an
MLP. Row-only: each prediction uses only the row's vectors. Trained on days < VALDAY (hard labels), fixed epochs, no early stop.
Usage: train_bin.py <name> [full]; env VALDAY, EPOCHS, D, SEED, EXTRA (1 = also feed the row's nn_x2 features to the MLP)."""
import polars as pl, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, sys, os, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; full = len(sys.argv) > 2; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
E = lambda k, d: type(d)(os.environ.get(k, d)); EP, D, SEED, BS, LR, EXTRA = E("EPOCHS", 4), E("D", 48), E("SEED", 0), E("BS", 4096), E("LR", 2e-3), E("EXTRA", 0)
torch.manual_seed(SEED); np.random.seed(SEED); dev = "cuda"
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
UV, PV = [f"feature{i}" for i in range(26, 33)], [f"feature{i}" for i in range(40, 47)]; V = UV + PV
cols = [f"{c}_{j}" for c in V for j in range(32)]
def load(n):
    t = pl.read_ipc(f"work/cache/{n}.feather", columns=cols); a = t.to_numpy().astype(np.float32).reshape(len(t), 14, 32)
    miss = np.isnan(a).all(2).astype(np.float32); a = np.nan_to_num(a); return a, miss
Xv, Mv = load("train"); Sv, Sm = load("test")
mu, sd = Xv.mean(0, keepdims=True), Xv.std(0, keepdims=True) + 1e-6; Xv = (Xv - mu) / sd; Sv = (Sv - mu) / sd     # per-dimension scaling (unsupervised)
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched"]); d = T["date"].to_numpy(); y = T["watched"].to_numpy().astype(np.float32)
Xe = Se = None
if EXTRA: z = np.load("work/cache/nn_x2.npz"); Xe, Se = z["Xn"], z["Sn"]
vd = np.datetime64(os.environ["VALDAY"]) if os.environ.get("VALDAY") else d.max(); tri, vai = np.where(d < vd)[0], np.where(d == vd)[0]
log(f"vectors 14x32, D {D}, extra {Xe.shape[1] if EXTRA else 0} | train rows {len(tri)} val {vd} {len(vai)}")
class BIN(nn.Module):
    def __init__(s):
        super().__init__()
        s.proj = nn.ModuleList([nn.Sequential(nn.Linear(32, D), nn.LayerNorm(D)) for _ in range(14)])
        s.A = nn.Parameter(torch.randn(7, 7, D, D) * D ** -0.5); s.B = nn.Parameter(torch.randn(7, 7, D, D) * D ** -0.5)   # per user-post pair
        s.att = nn.Sequential(nn.Linear(D, 32), nn.Tanh(), nn.Linear(32, 1))
        din = 14 * D + 49 * 1 + 21 + 21 + D + 14 + (Xe.shape[1] if EXTRA else 0)
        s.mlp = nn.Sequential(nn.Linear(din, 512), nn.SiLU(), nn.Dropout(0.2), nn.Linear(512, 256), nn.SiLU(), nn.Dropout(0.2), nn.Linear(256, 1))
    def forward(s, x, m, e=None):
        p = torch.stack([s.proj[i](x[:, i]) for i in range(14)], 1)                        # (B, 14, D)
        u, v = p[:, :7], p[:, 7:]
        au = torch.einsum("bid,ijde->bije", u, s.A); bv = torch.einsum("bjd,ijde->bije", v, s.B); h = au * bv   # (B, 7, 7, D)
        hs = h.sum(-1).flatten(1)                                                               # 49 learned bilinear scores
        hf = h.flatten(1, 2); w = torch.softmax(s.att(hf).squeeze(-1), 1); pooled = (w[..., None] * hf).sum(1)   # attention-pooled interaction vector
        iu, ju = torch.triu_indices(7, 7, 1); uu = (u[:, iu] * u[:, ju]).sum(-1); vv = (v[:, iu] * v[:, ju]).sum(-1)
        z = [p.flatten(1), hs, uu, vv, pooled, m] + ([e] if e is not None else [])
        return s.mlp(torch.cat(z, 1)).squeeze(1)
X, M, Y = torch.from_numpy(Xv).to(dev), torch.from_numpy(Mv).to(dev), torch.from_numpy(y).to(dev); XE = torch.from_numpy(Xe).to(dev) if EXTRA else None
def predict(net, x, m, e, idx):
    net.eval(); o = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 16384):
            j = torch.as_tensor(idx[i:i + 16384], device=x.device); o.append(torch.sigmoid(net(x[j], m[j], None if e is None else e[j]).float()).cpu())
    return torch.cat(o).numpy()
def fit(idx, vidx=None):
    net = BIN().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4); ti = torch.from_numpy(idx).to(dev)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EP * (len(idx) // BS), pct_start=0.1); hist = []
    for ep in range(EP):
        net.train(); perm = ti[torch.randperm(len(ti), device=dev)]; tl = 0.0
        for i in range(0, len(perm) - BS + 1, BS):
            b = perm[i:i + BS]
            with torch.autocast("cuda", dtype=torch.bfloat16): o = net(X[b], M[b], None if XE is None else XE[b]).float()
            loss = F.binary_cross_entropy_with_logits(o, Y[b]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step(); tl += loss.item()
        msg = f"ep {ep + 1}/{EP} loss {tl / max(1, len(perm) // BS):.4f}"
        if vidx is not None: a = roc_auc_score(y[vidx], predict(net, X, M, XE, vidx)); hist.append(a); msg += f" val AUC {a:.5f}"
        log(msg)
    return net, hist
net, hist = fit(tri, vai); p = predict(net, X, M, XE, vai); np.save(f"{out}/val_pred.npy", p); log(f"VAL AUC {roc_auc_score(y[vai], p):.5f} (final epoch; per-epoch {[round(h, 5) for h in hist]})")
if full:
    net, _ = fit(np.arange(len(y))); xs, ms = torch.from_numpy(Sv).to(dev), torch.from_numpy(Sm).to(dev); es = torch.from_numpy(Se).to(dev) if EXTRA else None
    ps = predict(net, xs, ms, es, np.arange(len(Sv))); ids = pl.read_ipc("work/cache/test.feather", columns=["id"])["id"]
    np.save(f"{out}/test_pred.npy", ps); pl.DataFrame({"id": ids, "watched": ps}).write_csv(f"subs/{name}.csv"); log(f"wrote subs/{name}.csv")
