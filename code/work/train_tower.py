"""ELIGIBLE TRACK: two-tower-style net. User tower (user-side columns), item tower (item-side columns + id embeddings),
pair encoder (per user-post columns, embedding similarities, target statistics); head on [u, v, u*v, pair].
Every input comes from the row itself. Usage: train_tower.py <name> [full]; env EPOCHS, SEED, D, DROPOUT, X2 (nn cache), VALDAY/SKIPDAY (rolling / gap fold), SOFT + TEACHER (distillation)."""
import polars as pl, numpy as np, torch, torch.nn as nn, json, sys, os, re, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; full = len(sys.argv) > 2; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
EP = int(os.environ.get("EPOCHS", 4)); SEED = int(os.environ.get("SEED", 0)); D = int(os.environ.get("D", 256)); DO = float(os.environ.get("DROPOUT", 0.3)); torch.manual_seed(SEED); np.random.seed(SEED); dev = "cuda"
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
meta = json.load(open("work/cache/meta.json")); ftype = json.load(open("work/cache/ftype.json"))
T = pl.read_ipc("work/cache/train.feather")
x2c = list(pl.read_ipc_schema("work/cache/train_x2.feather").keys())
skip = {"watched", "date", "request_id", "id", "wday"} | set(meta["strs"]); nums = [c for c in T.columns + x2c if c not in skip]
z = np.load(f"work/cache/nn_{os.environ.get('X2', 'x2')}.npz"); Xn, Sn = z["Xn"], z["Sn"]; nbase = len(nums)
def side(c):
    b = re.sub(r"_\d+$", "", c) if re.match(r"feature\d+_\d+$", c) else c
    return {"user": 0, "item": 1}.get(ftype.get(b, "cross"), 2)
sd = np.array([side(c) for c in nums] + [2] * (Xn.shape[1] - nbase)); iu, ii, ip = (np.where(sd == k)[0] for k in range(3))
cats = [c for c in meta["strs"] if c != "feature5" and 1 < meta["cat_info"][c]["vocab"] <= 5000]; card = [meta["cat_info"][c]["vocab"] + 1 for c in cats]
S = pl.read_ipc("work/cache/test.feather", columns=["id"] + cats); Xc = (T.select(cats).to_numpy() + 1).astype(np.int64); Sc = (S.select(cats).to_numpy() + 1).astype(np.int64)
y = T["watched"].to_numpy().astype(np.float32); va = (T["date"] == T["date"].max()).to_numpy(); ids = S["id"]; del T
log(f"user {len(iu)} item {len(ii)} pair {len(ip)} cats {len(cats)}")
def mlp(i, h, o): return nn.Sequential(nn.BatchNorm1d(i), nn.Linear(i, h), nn.SiLU(), nn.Dropout(DO), nn.Linear(h, o), nn.SiLU(), nn.Dropout(DO))
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.ModuleList([nn.Embedding(c, min(32, int(4 * c ** 0.25) + 2)) for c in card]); de = sum(e.embedding_dim for e in s.emb)
        s.u = mlp(len(iu), 768, D); s.v = mlp(len(ii) + de, 512, D); s.p = mlp(len(ip), 1024, D); s.head = nn.Sequential(nn.Linear(4 * D, 512), nn.SiLU(), nn.Dropout(DO), nn.Linear(512, 8))
        s.iu, s.ii, s.ip = (torch.from_numpy(a).to(dev) for a in (iu, ii, ip))
    def forward(s, x, c):
        u = s.u(x[:, s.iu]); v = s.v(torch.cat([x[:, s.ii]] + [m(c[:, i]) for i, m in enumerate(s.emb)], 1)); p = s.p(x[:, s.ip]); return s.head(torch.cat([u, v, u * v, p], 1))
def pred(net, X, C):
    net.eval(); o = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(X), 16384): o.append(torch.sigmoid(net(X[i:i + 16384], C[i:i + 16384]).float()).mean(1).cpu())
    return torch.cat(o).numpy()
SOFT = float(os.environ.get("SOFT", 0)); ysoft = ((1 - SOFT) * y + SOFT * np.nan_to_num(np.load(os.environ["TEACHER"]))).astype(np.float32) if SOFT else y
def fit(idx, epochs, vidx=None):
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3); bs = 4096; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * (len(idx) // bs), pct_start=0.1)
    X, C, yt, ti = torch.from_numpy(Xn).to(dev), torch.from_numpy(Xc).to(dev), torch.from_numpy(ysoft).to(dev), torch.from_numpy(idx).to(dev)
    for ep in range(epochs):
        net.train(); perm = ti[torch.randperm(len(ti), device=dev)]
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16): o = net(X[b], C[b])
            loss = nn.functional.binary_cross_entropy_with_logits(o.float(), yt[b][:, None].expand(-1, 8)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        if vidx is not None:
            vi = torch.from_numpy(vidx).to(dev); log(f"ep {ep + 1}/{epochs} val AUC {roc_auc_score(y[vidx], pred(net, X[vi], C[vi])):.5f}")
    return net, X, C
tri, vai = np.where(~va)[0], np.where(va)[0]
if os.environ.get("VALDAY"):                    # rolling fold: train days < VALDAY (gap fold also skips SKIPDAY), validate on VALDAY; final epoch used
    _dd = pl.read_ipc("work/cache/train.feather", columns=["date"])["date"].to_numpy(); _vd = np.datetime64(os.environ["VALDAY"]); tri, vai = np.where(_dd < _vd)[0], np.where(_dd == _vd)[0]
    if os.environ.get("SKIPDAY"): tri = tri[_dd[tri] != np.datetime64(os.environ["SKIPDAY"])]
net, X, C = fit(tri, EP, vai); vi = torch.from_numpy(vai).to(dev); p = pred(net, X[vi], C[vi]); np.save(f"{out}/val_pred.npy", p); log(f"VAL AUC {roc_auc_score(y[vai], p):.5f}")
if full:
    del net, X, C; torch.cuda.empty_cache(); net, X, C = fit(np.arange(len(y)), EP); del X, C; torch.cuda.empty_cache()
    ps = pred(net, torch.from_numpy(Sn).to(dev), torch.from_numpy(Sc).to(dev)); np.save(f"{out}/test_pred.npy", ps); pl.DataFrame({"id": ids, "watched": ps}).write_csv(f"subs/{name}.csv"); log(f"wrote subs/{name}.csv mean {ps.mean():.4f}")
