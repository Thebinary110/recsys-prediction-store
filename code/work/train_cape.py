"""CAPE stage 2-4 (eligible): residual correction of bl1 learned on baseline-conditioned hard pairs.
Usage: train_cape.py <VALDAY> <xgb3 val run> <xgb5> <lgb3> <nn3>     e.g. 2026-10-27 xgb3_f27 xgb5_27 lgb3_27 nn3_27
Training rows = days < VALDAY with their user-cross-fitted xgb3 scores (runs/cape_oof_<dd>/oof.npy). Nothing from VALDAY is
used for fitting: no early stopping, fixed epochs, standardisation and gate from training rows only.
Baseline position b(x) = empirical CDF of the training OOF scores evaluated at the row's own xgb3 score (a fitted lookup, so
each row is scored on its own). r_theta: MLP on the row-only features (nn_x2.npz, quantile-normal) + baseline logit + b.
Phase 1 (1 epoch): BCE on logit(base) + r (residual warm-up). Phase 2 (EP epochs): squared hinge on hard pairs inside each
batch: pos p, neg n with b_n >= b_p - DELTA; weight 2 if b_n > b_p (baseline mis-ordered) else 1; margin M.
Final: S = rank(bl1) + lam * g(b) * z(r); z = standardised with training mean/std; g = hard-pair involvement by baseline band
(training rows, max 1), or g = 1 (ungated). lam in {0.025, 0.05, 0.10}, identical on every fold."""
import polars as pl, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, sys, os, datetime as dt
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
day, n3, n5, nl, nn3 = sys.argv[1:6]; dd = day[-2:]; out = f"runs/cape{os.environ.get('TAG', '')}_{dd}"; os.makedirs(out, exist_ok=True)
E = lambda k, d: type(d)(os.environ.get(k, d)); EP, BS, DELTA, M, LR = E("EPOCHS", 3), E("BS", 8192), E("DELTA", 0.05), E("MARGIN", 1.0), E("LR", 1e-3); PAIRS = os.environ.get("PAIRS", "onesided")
torch.manual_seed(0); np.random.seed(0); dev = "cuda"
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); vd = np.datetime64(day)
tr, va = np.where(d < vd)[0], np.where(d == vd)[0]; y = T["watched"].to_numpy().astype(np.float32)
Xn = np.load("work/cache/nn_x2.npz")["Xn"]
oof = np.load(f"runs/cape_oof_{dd}/oof.npy"); assert len(oof) == len(tr)
bval = np.load(f"runs/{n3}/val_pred.npy"); assert len(bval) == len(va)
srt = np.sort(oof); cdf = lambda s: (np.searchsorted(srt, s, side="right") / len(srt)).astype(np.float32)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).astype(np.float32)
base = np.zeros(len(y), np.float32); bpos = np.zeros(len(y), np.float32)
base[tr], bpos[tr] = lg(oof), cdf(oof); base[va], bpos[va] = lg(bval), cdf(bval)
log(f"fold {day}: train rows {len(tr)} (OOF AUC {roc_auc_score(y[tr], oof):.5f}), val rows {len(va)} (xgb3 AUC {roc_auc_score(y[va], bval):.5f}); features {Xn.shape[1]} + 2")
class R(nn.Module):
    def __init__(s, din):
        super().__init__(); s.f = nn.Sequential(nn.Linear(din, 512), nn.SiLU(), nn.Dropout(0.2), nn.Linear(512, 256), nn.SiLU(), nn.Dropout(0.2), nn.Linear(256, 1))
    def forward(s, x): return s.f(x).squeeze(1)
X = torch.from_numpy(Xn).to(dev); Bl = torch.from_numpy(base).to(dev); Bp = torch.from_numpy(bpos).to(dev); Y = torch.from_numpy(y).to(dev)
inp = lambda i: torch.cat([X[i], Bl[i, None] / 4, Bp[i, None]], 1)
net = R(Xn.shape[1] + 2).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4); tri = torch.from_numpy(tr).to(dev)
def run_epoch(phase):
    net.train(); perm = tri[torch.randperm(len(tri), device=dev)]; tot, npairs = 0.0, 0
    for i in range(0, len(perm) - BS + 1, BS):
        b = perm[i:i + BS]
        with torch.autocast("cuda", dtype=torch.bfloat16): r = net(inp(b)).float()
        if phase == "bce": loss = F.binary_cross_entropy_with_logits(Bl[b] + r, Y[b])
        else:
            pm = Y[b] > 0.5; rp, rn, bp, bn = r[pm], r[~pm], Bp[b][pm], Bp[b][~pm]
            if PAIRS == "band": hard = (bn[None, :] - bp[:, None]).abs() < DELTA; w = hard.float()   # near-ties only, symmetric: baseline position cannot separate a pair
            else: hard = bn[None, :] >= bp[:, None] - DELTA; w = hard.float() * (1 + (bn[None, :] > bp[:, None]).float())
            loss = (w * F.relu(M - (rp[:, None] - rn[None, :])) ** 2).sum() / w.sum().clamp(min=1); npairs += int(hard.sum())
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.item()
    return tot / max(1, len(perm) // BS), npairs
l, _ = run_epoch("bce"); log(f"warm-up BCE epoch loss {l:.4f}")
for ep in range(EP): l, n = run_epoch("hinge"); log(f"hinge epoch {ep + 1}/{EP} loss {l:.4f} hard pairs {n}")
@torch.no_grad()
def score(idx):
    net.eval(); o = []
    for i in range(0, len(idx), 65536):
        j = torch.as_tensor(idx[i:i + 65536], device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): o.append(net(inp(j)).float().cpu())
    return torch.cat(o).numpy()
rtr, rva = score(tr), score(va); mu, sd = rtr.mean(), rtr.std(); z = (rva - mu) / sd
# gate: per baseline band (20 bands of b), mean number of hard partners per row on TRAINING rows (sampled), scaled to max 1
ytr, btr = y[tr], bpos[tr]; ps, ns = np.sort(btr[ytr == 1]), np.sort(btr[ytr == 0])
part = np.where(ytr == 1, len(ns) - np.searchsorted(ns, btr - DELTA, side="left"), np.searchsorted(ps, btr + DELTA, side="right"))
if PAIRS == "band": part = np.where(ytr == 1, np.searchsorted(ns, btr + DELTA) - np.searchsorted(ns, btr - DELTA), np.searchsorted(ps, btr + DELTA) - np.searchsorted(ps, btr - DELTA))
bands = np.minimum((btr * 20).astype(int), 19); gb = np.array([part[bands == k].mean() if (bands == k).any() else 0 for k in range(20)]); gb = gb / gb.max()
gva = gb[np.minimum((bpos[va] * 20).astype(int), 19)]
np.save(f"{out}/r_val.npy", rva); np.save(f"{out}/gate_val.npy", gva)
log(f"residual: training-standardised val z mean {z.mean():+.3f} sd {z.std():.3f}; AUC of r alone on val {roc_auc_score(y[va], rva):.5f}; gate by band {np.round(gb, 2).tolist()}")
# evaluation
yv = y[va]; rk = lambda p: rankdata(p) / len(p)
P = {k: np.load(f"runs/{k}/val_pred.npy") for k in (n3, n5, nl, nn3)}
bl1 = 0.4 * rk(P[n3]) + 0.4 * rk(P[n5]) + 0.1 * rk(P[nl]) + 0.1 * rk(P[nn3])
R0 = pl.read_parquet("data/train.parquet", columns=["feature23"])["feature23"]; past = d < vd
cnt = pl.DataFrame({"k": R0.filter(pl.Series(past))}).group_by("k").agg(pl.len().alias("n"))
cold = pl.DataFrame({"k": R0.filter(pl.Series(d == vd))}).join(cnt, on="k", how="left")["n"].fill_null(0).to_numpy() < 1100
sim = pl.read_ipc("work/cache/train_x2.feather", columns=["cos_feature30_feature46"])["cos_feature30_feature46"].to_numpy()[va]; qs = np.quantile(sim, [.25, .5, .75]); sq = np.searchsorted(qs, sim)
rq = T["request_id"].filter(pl.Series(d == vd)).cast(pl.Categorical).to_physical().to_numpy()
uq, inv = np.unique(rq, return_inverse=True); rows = np.argsort(inv, kind="stable"); st = np.r_[0, np.cumsum(np.bincount(inv))]
rng = np.random.default_rng(0); draws = [np.concatenate([rows[st[k]:st[k + 1]] for k in rng.integers(0, len(uq), len(uq))]) for _ in range(500)]
A = lambda p, m=slice(None): roc_auc_score(yv[m], p[m])
def line(tag, s):
    t = f"  {tag:16s} global {A(s):.5f}  cold {A(s, cold):.5f}  simQ " + " ".join(f"{A(s, sq == k):.4f}" for k in range(4))
    if tag != "bl1":
        dd_ = np.array([A(s, i) - A(bl1, i) for i in draws]); t += f"  | diff {A(s) - A(bl1):+.5f} CI [{np.quantile(dd_, .025):+.5f}, {np.quantile(dd_, .975):+.5f}] cold {A(s, cold) - A(bl1, cold):+.5f}"
    log(t)
line("bl1", bl1)
for lam in (0.025, 0.05, 0.10):
    line(f"ungated {lam}", bl1 + lam * z); line(f"gated {lam}", bl1 + lam * gva * z)
