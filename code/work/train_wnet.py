"""ELIGIBLE TRACK: WatchNet = custom row-only network built from what the earlier experiments showed.
  (1) trunk: TabM (k BatchEnsemble MLPs) on the quantile-normal row features + low-cardinality categoricals (best neural member so far);
  (2) vector block: the row's 14 raw 32-d vectors as tokens (projection + type embedding) -> 2 self-attention layers -> pooled summary,
      concatenated to the trunk input (learned user x post interactions instead of only the fixed dot / cos features);
  (3) training losses: BCE on the distilled target (SOFT, forward-chained teacher) + LAM * within-request listwise loss on the hard labels
      (rows of a request compete: softmax over the request's rows vs its watched rows). The request is used only to group TRAINING rows
      in the loss; the network input is one row, and inference scores each row alone.
Usage: train_wnet.py <name>; env VALDAY, SKIPDAY, X2, SOFT, TEACHER, LAM, K, EPOCHS, BS, LR, WD, DROPOUT, DV (vector block width), SEED, NOVEC=1 (ablation: no vector block)."""
import polars as pl, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, json, sys, os, datetime as dt
from sklearn.metrics import roc_auc_score
import tabm
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
E = lambda k, d: type(d)(os.environ.get(k, d))
KM, EP, BS, LR, WD, DO, CATMAX, LAM, DV, NOVEC = E("K", 32), E("EPOCHS", 6), E("BS", 4096), E("LR", 1e-3), E("WD", 3e-4), E("DROPOUT", 0.15), E("CATMAX", 250), E("LAM", 0.2), E("DV", 64), E("NOVEC", 0)
torch.manual_seed(E("SEED", 0)); np.random.seed(E("SEED", 0)); dev = "cuda"
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
meta = json.load(open("work/cache/meta.json")); L = meta["lists"]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"] + meta["strs"])
Xn = np.load(f"work/cache/nn_{os.environ.get('X2', 'x2')}.npz")["Xn"]
base = [c for c in pl.read_ipc_schema("work/cache/train.feather") if c not in {"watched", "date", "request_id", "id", "wday"} | set(meta["strs"])]
names = base + list(pl.read_ipc_schema("work/cache/train_x2.feather"))
keepc = [i for i, c in enumerate(names) if not c.startswith("ten_")] + list(range(len(names), Xn.shape[1])); Xn = Xn[:, keepc]
cats = [c for c in meta["strs"] if c != "feature5" and 1 < meta["cat_info"][c]["vocab"] <= CATMAX]; card = [meta["cat_info"][c]["vocab"] + 1 for c in cats]
Xc = (T.select(cats).to_numpy() + 1).astype(np.int64); y = T["watched"].to_numpy().astype(np.float32); d = T["date"].to_numpy()
rid = T["request_id"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64); del T
V = np.nan_to_num(pl.read_ipc("work/cache/train.feather", columns=[f"{c}_{j}" for c in L for j in range(32)]).to_numpy().astype(np.float32)).reshape(len(y), len(L), 32)
V /= (np.sqrt((V ** 2).mean((0, 2), keepdims=True)) + 1e-6)                       # per-vector scale
vd = np.datetime64(os.environ["VALDAY"]) if os.environ.get("VALDAY") else d.max()
tri, vai = np.where(d < vd)[0], np.where(d == vd)[0]
if os.environ.get("SKIPDAY"): tri = tri[d[tri] != np.datetime64(os.environ["SKIPDAY"])]
SOFT = E("SOFT", 0.0); ysoft = ((1 - SOFT) * y + SOFT * np.nan_to_num(np.load(os.environ["TEACHER"]))).astype(np.float32) if SOFT else y
log(f"numeric {Xn.shape[1]} cats {len(cats)} vectors {len(L)} | train rows {len(tri)} val day {vd} rows {len(vai)} | k {KM} SOFT {SOFT} LAM {LAM} NOVEC {NOVEC}")
class WatchNet(nn.Module):
    def __init__(s):
        super().__init__()
        if not NOVEC:
            s.proj = nn.Linear(32, DV); s.typ = nn.Parameter(torch.zeros(len(L), DV)); nn.init.normal_(s.typ, std=0.02)
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(DV, 4, DV * 2, dropout=0.1, batch_first=True, norm_first=True), 2); s.norm = nn.LayerNorm(DV)
        s.trunk = tabm.TabM.make(n_num_features=Xn.shape[1] + (0 if NOVEC else DV), cat_cardinalities=card, d_out=1, k=KM, dropout=DO)
    def forward(s, x, c, v):
        if not NOVEC: x = torch.cat([x, s.norm(s.enc(s.proj(v) + s.typ).mean(1))], 1)
        return s.trunk(x, c).squeeze(-1)                                         # (B, k) logits
def listwise(o, yb, r):                                                          # o (B, k); softmax over the rows of each request in the batch
    u, inv = torch.unique(r, return_inverse=True); n = len(u); idx = inv[:, None].expand_as(o)
    mx = torch.full((n, o.shape[1]), -1e9, device=o.device).scatter_reduce(0, idx, o, "amax"); lse = torch.log(torch.zeros(n, o.shape[1], device=o.device).scatter_add(0, idx, torch.exp(o - mx[inv])) + 1e-12) + mx
    npos = torch.zeros(n, device=o.device).scatter_add(0, inv, yb); w = yb / npos[inv].clamp(min=1)          # each request with a watch has total weight 1
    return -(w[:, None] * (o - lse[inv])).sum() / (o.shape[1] * (npos > 0).sum().clamp(min=1))
def predict(net, X, C, VV, idx):
    net.eval(); o = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 16384):
            j = torch.as_tensor(idx[i:i + 16384], device=dev); o.append(torch.sigmoid(net(X[j], C[j], VV[j]).float()).mean(1).cpu())
    return torch.cat(o).numpy()
net = WatchNet().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
X = torch.from_numpy(Xn).to(dev); C = torch.from_numpy(Xc).to(dev); VV = torch.from_numpy(V).to(dev); Y = torch.from_numpy(ysoft).to(dev); YH = torch.from_numpy(y).to(dev); R = torch.from_numpy(rid).to(dev)
steps = EP * (len(tri) // BS); sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.1); rtr = rid[tri]; nreq = rid.max() + 1
for ep in range(EP):
    net.train(); key = np.random.permutation(nreq)[rtr]; order = torch.from_numpy(tri[np.argsort(key, kind="stable")]).to(dev)   # whole requests stay together inside a batch
    nb = len(order) // BS; tl = tll = 0.0
    for bi in np.random.permutation(nb):
        b = order[bi * BS:(bi + 1) * BS]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = net(X[b], C[b], VV[b]).float()
        l1 = F.binary_cross_entropy_with_logits(o, Y[b][:, None].expand_as(o)); l2 = listwise(o, YH[b], R[b]) if LAM else o.sum() * 0
        loss = l1 + LAM * l2; opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step(); tl += l1.item(); tll += float(l2)
    p = predict(net, X, C, VV, vai); log(f"ep {ep + 1}/{EP} bce {tl / nb:.4f} list {tll / nb:.4f} val AUC {roc_auc_score(y[vai], p):.5f}")
np.save(f"{out}/val_pred.npy", p); log(f"VAL AUC {roc_auc_score(y[vai], p):.5f} (final epoch, no selection)")
