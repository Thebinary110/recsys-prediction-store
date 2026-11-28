"""ELIGIBLE TRACK: TabR-style retrieval model (Gorishniy et al., ICLR 2024), written from the paper (no TabR package).
Encoder f(x) (MLP on the row-only features of xgb3, quantile-normal, ten_* dropped). Memory = a fixed sample of TRAINING
rows (days before the validation day; for test: all training days) with their labels. For each query row: keys
k = Wk f(x); similarity = -||k - k_j||^2 to memory keys; top-NB neighbours; value = label embedding + T(k - k_j);
softmax-weighted context added to f(x); MLP head. A query never retrieves rows of its own request or its own user, so
training matches test, where the memory holds only training rows. Each test row depends only on itself and the fixed
training memory. Usage: train_tabr.py <name> [full]; env MEM, NB, D, EPOCHS, BS, LR, VALDAY."""
import polars as pl, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, json, sys, os, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; full = len(sys.argv) > 2; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
E = lambda k, d: type(d)(os.environ.get(k, d))
MEM, NB, D, EP, BS, LR = E("MEM", 200000), E("NB", 32), E("D", 256), E("EPOCHS", 5), E("BS", 2048), E("LR", 5e-4)
torch.manual_seed(E("SEED", 0)); np.random.seed(E("SEED", 0)); dev = "cuda"
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
meta = json.load(open("work/cache/meta.json")); z = np.load("work/cache/nn_x2.npz"); Xn, Sn = z["Xn"], z["Sn"]
base = [c for c in pl.read_ipc_schema("work/cache/train.feather") if c not in {"watched", "date", "request_id", "id", "wday"} | set(meta["strs"])]
names = base + list(pl.read_ipc_schema("work/cache/train_x2.feather")); keepc = [i for i, c in enumerate(names) if not c.startswith("ten_")] + list(range(len(names), Xn.shape[1]))
Xn, Sn = Xn[:, keepc], Sn[:, keepc]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); raw = pl.read_parquet("data/train.parquet", columns=["feature5"])
y = T["watched"].to_numpy().astype(np.float32); d = T["date"].to_numpy()
rq = T["request_id"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64); us = raw["feature5"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
ids = pl.read_ipc("work/cache/test.feather", columns=["id"])["id"]; del T, raw
vd = np.datetime64(os.environ["VALDAY"]) if os.environ.get("VALDAY") else d.max(); tri, vai = np.where(d < vd)[0], np.where(d == vd)[0]
log(f"features {Xn.shape[1]} | train rows {len(tri)} val {vd} {len(vai)} | memory {MEM} neighbours {NB} d {D}")
class TabR(nn.Module):
    def __init__(s, din):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(din, 512), nn.ReLU(), nn.Dropout(0.15), nn.Linear(512, D)); s.norm = nn.LayerNorm(D); s.wk = nn.Linear(D, D)
        s.ylab = nn.Embedding(2, D); s.t = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Dropout(0.1), nn.Linear(D, D, bias=False))
        s.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 256), nn.ReLU(), nn.Dropout(0.15), nn.Linear(256, 1))
    def keys(s, x):
        h = s.enc(x); return h, s.wk(s.norm(h))
    def forward(s, x, mk, my, mask=None):                      # mk (M, D) memory keys, my (M,) labels, mask (B, M) True = forbidden
        h, k = s.keys(x); sim = -(k.pow(2).sum(1, keepdim=True) - 2 * k @ mk.t() + mk.pow(2).sum(1)[None])
        if mask is not None: sim = sim.masked_fill(mask, -1e9)
        top, idx = sim.topk(NB, dim=1); kj = mk[idx]; v = s.ylab(my[idx]) + s.t(k[:, None, :] - kj)
        ctx = (torch.softmax(top, 1)[..., None] * v).sum(1); return s.head(h + ctx).squeeze(1)
def run(net, Xq, qidx, mem, train_mode=False, Y=None, opt=None, qrq=None, qus=None):
    X = torch.from_numpy(Xn).to(dev); mm = torch.from_numpy(mem).to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        net.eval(); mk = torch.cat([net.keys(X[mm[i:i + 32768]])[1].float() for i in range(0, len(mm), 32768)])
    my = torch.from_numpy(y[mem].astype(np.int64)).to(dev); mrq = torch.from_numpy(rq[mem]).to(dev); mus = torch.from_numpy(us[mem]).to(dev)
    Q = torch.from_numpy(Xq).to(dev) if Xq is not Xn else X; out = []; tl = 0.0
    order = np.random.permutation(qidx) if train_mode else qidx; net.train(train_mode)
    for i in range(0, len(order), BS):
        b = order[i:i + BS]; xb = Q[torch.as_tensor(b, device=dev)]
        mask = None
        if qrq is not None:
            br = torch.as_tensor(qrq[b], device=dev); bu = torch.as_tensor(qus[b], device=dev); mask = (br[:, None] == mrq[None]) | (bu[:, None] == mus[None])
        if train_mode:
            with torch.autocast("cuda", dtype=torch.bfloat16): o = net(xb, mk, my, mask).float()
            loss = F.binary_cross_entropy_with_logits(o, torch.as_tensor(Y[b], device=dev)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl += loss.item()
        else:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): out.append(torch.sigmoid(net(xb, mk, my, mask).float()).cpu())
    return tl / max(1, len(order) // BS) if train_mode else torch.cat(out).numpy()
def fit(pool, vidx=None):
    net = TabR(Xn.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4); hist, best = [], None
    for ep in range(EP):
        mem = np.sort(np.random.choice(pool, min(MEM, len(pool)), replace=False))   # fresh training-row memory each epoch
        tl = run(net, Xn, pool, mem, True, y, opt, rq, us); msg = f"ep {ep + 1}/{EP} loss {tl:.4f}"
        if vidx is not None:
            p = run(net, Xn, vidx, mem, qrq=rq, qus=us); a = roc_auc_score(y[vidx], p); hist.append(a); msg += f" val AUC {a:.5f}"
            if a >= max(hist): best = p
        log(msg)
    return net, hist, best
net, hist, p = fit(tri, vai); np.save(f"{out}/val_pred.npy", p); log(f"VAL AUC {max(hist):.5f} best_ep {int(np.argmax(hist)) + 1}")
if full:
    EP = int(np.argmax(hist)) + 1; del net; torch.cuda.empty_cache(); allr = np.arange(len(y)); net, _, _ = fit(allr)
    mem = np.sort(np.random.RandomState(1).choice(allr, min(MEM, len(allr)), replace=False)); ps = run(net, Sn, np.arange(len(Sn)), mem)
    np.save(f"{out}/test_pred.npy", ps); pl.DataFrame({"id": ids, "watched": ps}).write_csv(f"subs/{name}.csv"); log(f"wrote subs/{name}.csv mean {ps.mean():.4f}")
