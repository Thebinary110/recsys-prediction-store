"""ELIGIBLE: WatchCL - tabular Transformer with joint supervised + contrastive training (after the Layer 6 2023 ShareChat
solution: quantile features, feature corruption, joint BCE + contrastive, then supervised fine-tuning).
Tokens per row (all from the row itself): 14 vector tokens (each 32-d supplied vector projected), ~64 numeric-group tokens
(the remaining quantile-normal numeric columns of nn_<X2>.npz split into contiguous groups, each group projected), 16
categorical tokens (learned embeddings of the low-cardinality string codes), + CLS. Transformer encoder, D=128.
MODE=sup : BCE only, no corruption (baseline).  MODE=cl : epochs 1..EPOCHS with L = 0.6 BCE(view1) + 0.4 InfoNCE(view1, view2)
(views: each numeric / vector column replaced with a value from another row of the batch with prob CORR, token dropout 10 %),
then FT epochs of BCE only on clean rows. Training rows only (days < VALDAY, minus SKIPDAY); test rows never used.
Usage: train_watchcl.py <name>; env MODE, VALDAY, SKIPDAY, X2, EPOCHS, FT, CORR, SEED."""
import polars as pl, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, json, sys, os, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
E = lambda k, d: type(d)(os.environ.get(k, d)); MODE, EP, FT, CORR, SEED, X2 = E("MODE", "cl"), E("EPOCHS", 4), E("FT", 1), E("CORR", 0.15), E("SEED", 0), E("X2", "x2")
D, NL, NH, BS, LR, NG = 128, 4, 8, 2048, 5e-4, 64
torch.manual_seed(SEED); np.random.seed(SEED); dev = "cuda"
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
meta = json.load(open("work/cache/meta.json"))
log("loading features"); z = np.load(f"work/cache/nn_{X2}.npz"); Xn = z["Xn"]; log("features loaded", Xn.shape)
skip = {"watched", "date", "request_id", "id", "wday"} | set(meta["strs"])
names = [c for c in list(pl.read_ipc_schema("work/cache/train.feather")) + list(pl.read_ipc_schema(f"work/cache/train_{X2}.feather")) if c not in skip]
names += [f"_flag{i}" for i in range(Xn.shape[1] - len(names))]
vec_idx = [[names.index(f"feature{v}_{j}") for j in range(32)] for v in list(range(26, 33)) + list(range(40, 47))]
vset = {i for g in vec_idx for i in g}; rest = [i for i in range(len(names)) if i not in vset]; groups = np.array_split(np.array(rest), NG)
cats = [c for c in meta["strs"] if c != "feature5" and 1 < meta["cat_info"][c]["vocab"] <= 5000]; card = [meta["cat_info"][c]["vocab"] + 1 for c in cats]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched"] + cats); Xc = (T.select(cats).to_numpy() + 1).astype(np.int64)
y = T["watched"].to_numpy().astype(np.float32); d = T["date"].to_numpy(); del T
vd = np.datetime64(os.environ.get("VALDAY", "2026-10-28")); tri, vai = np.where(d < vd)[0], np.where(d == vd)[0]
if os.environ.get("SKIPDAY"): tri = tri[d[tri] != np.datetime64(os.environ["SKIPDAY"])]
log(f"MODE {MODE} X2 {X2} | tokens: 14 vectors + {NG} numeric groups ({len(rest)} cols) + {len(cats)} categoricals + CLS | train {len(tri)} val {vd} {len(vai)}")
class WatchCL(nn.Module):
    def __init__(s):
        super().__init__()
        s.vproj = nn.ModuleList([nn.Linear(32, D) for _ in range(14)]); s.gproj = nn.ModuleList([nn.Linear(len(g), D) for g in groups])
        s.cemb = nn.ModuleList([nn.Embedding(c, D) for c in card]); s.cls = nn.Parameter(torch.zeros(1, 1, D)); s.pos = nn.Parameter(torch.randn(1, 1 + 14 + NG + len(cats), D) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, NH, 4 * D, 0.1, batch_first=True, norm_first=True, activation="gelu"), NL)
        s.norm = nn.LayerNorm(D); s.head = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Linear(128, 1)); s.proj = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Linear(128, 64))
    def forward(s, xn, xc, tokdrop=0.0):
        t = [s.vproj[i](xn[:, g]) for i, g in enumerate(VI)] + [s.gproj[i](xn[:, g]) for i, g in enumerate(GI)] + [e(xc[:, i]) for i, e in enumerate(s.cemb)]
        h = torch.stack(t, 1)
        if tokdrop > 0: h = h * (torch.rand(h.shape[0], h.shape[1], 1, device=h.device) > tokdrop)
        h = torch.cat([s.cls.expand(len(h), -1, -1), h], 1) + s.pos; c = s.norm(s.enc(h)[:, 0]); return s.head(c).squeeze(1), s.proj(c)
X = torch.from_numpy(Xn).to(dev); C = torch.from_numpy(Xc).to(dev); Y = torch.from_numpy(y).to(dev)
VI = [torch.tensor(g, device=dev) for g in vec_idx]; GI = [torch.tensor(g, device=dev) for g in groups]
def corrupt(xb):
    m = torch.rand_like(xb) < CORR; perm = torch.randint(0, len(xb), xb.shape, device=dev)
    return torch.where(m, torch.gather(xb, 0, perm), xb)          # replace with the same column's value from another training row
@torch.no_grad()
def predict(net, idx):
    net.eval(); o = []
    for i in range(0, len(idx), 8192):
        j = torch.as_tensor(idx[i:i + 8192], device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): o.append(torch.sigmoid(net(X[j], C[j])[0].float()).cpu())
    return torch.cat(o).numpy()
net = WatchCL().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4); ti = torch.from_numpy(tri).to(dev)
total = (EP + (FT if MODE == "cl" else 0)) * (len(tri) // BS); sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=total, pct_start=0.05)
def epoch(kind):
    net.train(); perm = ti[torch.randperm(len(ti), device=dev)]; tb = tc = 0.0; n = 0
    for i in range(0, len(perm) - BS + 1, BS):
        b = perm[i:i + BS]; xb, cb, yb = X[b], C[b], Y[b]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if kind == "joint":
                l1, z1 = net(corrupt(xb), cb, 0.1); _, z2 = net(corrupt(xb), cb, 0.1)
                z1, z2 = F.normalize(z1.float(), dim=1), F.normalize(z2.float(), dim=1); sim = z1 @ z2.t() / 0.1; lab = torch.arange(len(sim), device=dev)
                lc = 0.5 * (F.cross_entropy(sim, lab) + F.cross_entropy(sim.t(), lab)); lb = F.binary_cross_entropy_with_logits(l1.float(), yb); loss = 0.6 * lb + 0.4 * lc; tc += lc.item()
            else:
                lb = F.binary_cross_entropy_with_logits(net(xb, cb)[0].float(), yb); loss = lb
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tb += lb.item(); n += 1
        if n % 100 == 0: log(f'  step {n}/{len(perm) // BS} bce {tb / n:.4f}')
    return tb / n, tc / n
plan = (["joint"] * EP + ["sup"] * FT) if MODE == "cl" else ["sup"] * EP
for k, kind in enumerate(plan):
    lb, lc = epoch(kind); a = roc_auc_score(y[vai], predict(net, vai)); log(f"ep {k + 1}/{len(plan)} [{kind}] bce {lb:.4f} contrastive {lc:.4f} val AUC {a:.5f}")
p = predict(net, vai); np.save(f"{out}/val_pred.npy", p); log(f"VAL AUC {roc_auc_score(y[vai], p):.5f} (final epoch, fixed schedule)")
