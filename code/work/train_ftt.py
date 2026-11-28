"""ELIGIBLE TRACK: feature-token Transformer with contrastive self-supervision (recipe of the RecSys Challenge 2023 winner).
Every numeric feature is quantile-binned (bins fitted on train) and embedded; categorical ids are embedded; a [CLS]
token reads the row; 2 phases: joint loss ALPHA*supervised + (1-ALPHA)*NT-Xent contrastive (two views per row from
feature corruption + embedding dropout), then supervised-only fine-tuning. Inputs come from the row only.
Usage: train_ftt.py <name> [full]; env K (numeric features, by lgb3 gain), BINS, D, LAYERS, HEADS, EP1, EP2, ALPHA,
SOFT (teacher-target share), SEED, BS."""
import polars as pl, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, json, sys, os, math, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; full = len(sys.argv) > 2; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
E = lambda k, d: type(d)(os.environ.get(k, d))
K, BINS, D, NL, NH = E("K", 160), E("BINS", 64), E("D", 128), E("LAYERS", 4), E("HEADS", 8)
EP1, EP2, ALPHA, SOFT, SEED, BS = E("EP1", 3), E("EP2", 2), E("ALPHA", 0.6), E("SOFT", 1.0), E("SEED", 0), E("BS", 2048)
CORR, EDROP, TAU = E("CORR", 0.3), E("EDROP", 0.15), E("TAU", 0.2)
torch.manual_seed(SEED); np.random.seed(SEED); dev = "cuda"
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
meta = json.load(open("work/cache/meta.json")); order = json.load(open("work/cache/gain_order_lgb3.json"))
cats = [c for c in meta["strs"] if c != "feature5" and 1 < meta["cat_info"][c]["vocab"] <= 5000]
nums = [c for c in order if c not in cats][:K]
def load(n):
    a = pl.read_ipc(f"work/cache/{n}.feather"); b = pl.read_ipc(f"work/cache/{n}_x2.feather")
    have = set(a.columns); return pl.concat([a, b.select([c for c in b.columns if c not in have])], how="horizontal")
T = load("train"); y = T["watched"].to_numpy().astype(np.float32); va = (T["date"] == T["date"].max()).to_numpy()
Xr = T.select(nums).to_numpy().astype(np.float32); Cr = (T.select(cats).to_numpy() + 1).astype(np.int64); del T
edges = []
for j in range(Xr.shape[1]):                                     # quantile edges from the training rows only
    v = Xr[:, j]; v = v[np.isfinite(v)]; e = np.unique(np.quantile(v, np.linspace(0, 1, BINS + 1)[1:-1])) if len(v) else np.array([0.0]); edges.append(e.astype(np.float32))
def binize(X):
    B = np.zeros(X.shape, np.int16)
    for j, e in enumerate(edges):
        v = X[:, j]; b = np.searchsorted(e, v, side="right") + 1; b[~np.isfinite(v)] = 0; B[:, j] = b   # 0 = missing
    return B
Xb = binize(Xr); del Xr
S = load("test"); ids = S["id"]; Sb = binize(S.select(nums).to_numpy().astype(np.float32)); Sc = (S.select(cats).to_numpy() + 1).astype(np.int64); del S
ccard = [meta["cat_info"][c]["vocab"] + 1 for c in cats]
ysoft = ((1 - SOFT) * y + SOFT * np.load("work/cache/teacher_oof.npy")).astype(np.float32) if SOFT else y
log(f"numeric tokens {len(nums)} (bins {BINS}) cat tokens {len(cats)} | d {D} layers {NL} heads {NH} | EP1 {EP1} (alpha {ALPHA}) EP2 {EP2} | SOFT {SOFT}")
class FTT(nn.Module):
    def __init__(s):
        super().__init__()
        s.nemb = nn.Parameter(torch.randn(len(nums), BINS + 2, D) * 0.02)             # one table per numeric feature
        s.cemb = nn.ModuleList([nn.Embedding(c, D) for c in ccard]); s.cls = nn.Parameter(torch.zeros(1, 1, D))
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, NH, 2 * D, 0.1, batch_first=True, norm_first=True, activation="gelu"), NL, enable_nested_tensor=False)
        s.norm = nn.LayerNorm(D); s.head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1)); s.proj = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, 64))
        s.ar = torch.arange(len(nums), device=dev)
    def embed(s, xb, xc):
        e = s.nemb[s.ar[None, :], xb.long()]                                                 # (B, K, D)
        c = torch.stack([m(xc[:, i]) for i, m in enumerate(s.cemb)], 1); return torch.cat([e, c], 1)
    def forward(s, e):
        h = s.tr(torch.cat([s.cls.expand(len(e), -1, -1), e], 1)); return s.norm(h[:, 0])
def corrupt(xb, xc, pool_b, pool_c):
    """feature corruption: replace a CORR share of each row's values with values from random other training rows"""
    m = torch.rand(xb.shape, device=dev) < CORR; r = torch.randint(0, len(pool_b), (len(xb),), device=dev); xb = torch.where(m, pool_b[r], xb)
    m = torch.rand(xc.shape, device=dev) < CORR; xc = torch.where(m, pool_c[r], xc); return xb, xc
def nt_xent(z1, z2):
    z = F.normalize(torch.cat([z1, z2]), dim=1); s = z @ z.t() / TAU; n = len(z1); s.fill_diagonal_(-1e4)
    t = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(dev); return F.cross_entropy(s, t)
def predict(net, B, C, idx=None):
    net.eval(); idx = np.arange(len(B)) if idx is None else idx; o = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 8192):
            j = idx[i:i + 8192]; xb = torch.from_numpy(B[j]).to(dev); xc = torch.from_numpy(C[j]).to(dev); o.append(torch.sigmoid(net.head(net(net.embed(xb, xc))).float()).squeeze(1).cpu())
    return torch.cat(o).numpy()
def fit(tri, vai=None):
    net = FTT().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    steps = (EP1 + EP2) * (len(tri) // BS); warm = min(2000, steps // 10)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    XB = torch.from_numpy(Xb).to(dev); XC = torch.from_numpy(Cr).to(dev); YT = torch.from_numpy(ysoft).to(dev); TI = torch.from_numpy(tri).to(dev); hist = []
    for ep in range(EP1 + EP2):
        net.train(); joint = ep < EP1; perm = TI[torch.randperm(len(TI), device=dev)]; tl = 0.0
        for i in range(0, len(perm) - BS + 1, BS):
            b = perm[i:i + BS]; xb, xc, yb = XB[b], XC[b], YT[b]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if joint:
                    pb = XB[perm[torch.randint(0, len(perm), (BS,), device=dev)]]; pc = XC[perm[torch.randint(0, len(perm), (BS,), device=dev)]]
                    v1 = net.embed(*corrupt(xb, xc, pb, pc)); v2 = F.dropout(net.embed(xb, xc), EDROP)
                    h1, h2 = net(v1), net(v2); sup = F.binary_cross_entropy_with_logits(net.head(h2).float().squeeze(1), yb)
                    loss = ALPHA * sup + (1 - ALPHA) * nt_xent(net.proj(h1).float(), net.proj(h2).float())
                else:
                    loss = F.binary_cross_entropy_with_logits(net.head(net(net.embed(xb, xc))).float().squeeze(1), yb)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tl += loss.item()
        msg = f"ep {ep + 1}/{EP1 + EP2} ({'joint' if joint else 'supervised'}) loss {tl / max(1, len(perm) // BS):.4f}"
        if vai is not None:
            a = roc_auc_score(y[vai], predict(net, Xb, Cr, vai)); hist.append(a); msg += f" val AUC {a:.5f}"
        log(msg)
    return net, hist
tri, vai = np.where(~va)[0], np.where(va)[0]
net, hist = fit(tri, vai); p = predict(net, Xb, Cr, vai); np.save(f"{out}/val_pred.npy", p); log(f"VAL AUC {roc_auc_score(y[vai], p):.5f} best_ep {int(np.argmax(hist)) + 1}")
if full:
    del net; torch.cuda.empty_cache(); net, _ = fit(np.arange(len(y))); ps = predict(net, Sb, Sc)
    np.save(f"{out}/test_pred.npy", ps); pl.DataFrame({"id": ids, "watched": ps}).write_csv(f"subs/{name}.csv"); log(f"wrote subs/{name}.csv mean {ps.mean():.4f}")
