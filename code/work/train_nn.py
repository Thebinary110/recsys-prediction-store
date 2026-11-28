"""MLP with id embeddings on the row features (GPU). Numerics: quantile -> normal (fit on train), NaN -> 0 + NaN flag for
sparse columns; ids: embeddings (vocab from train, unseen -> 0). k parallel heads share the trunk (BatchEnsemble-like
averaging). Usage: train_nn.py <name> [full]; env X2, EPOCHS, SEED, WIDTH, DROPOUT."""
import polars as pl, numpy as np, torch, torch.nn as nn, json, sys, os, datetime as dt
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; full = len(sys.argv) > 2; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
EP = int(os.environ.get("EPOCHS", 6)); SEED = int(os.environ.get("SEED", 0)); W = int(os.environ.get("WIDTH", 1024)); DO = float(os.environ.get("DROPOUT", 0.2)); X2 = os.environ.get("X2", "x2")
torch.manual_seed(SEED); np.random.seed(SEED)
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
meta = json.load(open("work/cache/meta.json"))
def load(n):
    T = pl.read_ipc(f"work/cache/{n}.feather"); return pl.concat([T, pl.read_ipc(f"work/cache/{n}_{X2}.feather")], how="horizontal") if X2 else T
T, S = load("train"), load("test")
cats = [c for c in meta["strs"] if c != "feature5" and 1 < meta["cat_info"][c]["vocab"] <= int(os.environ.get("CATMAX", 5000))]
skip = {"watched", "date", "request_id", "id", "wday"} | set(meta["strs"])
nums = [c for c in T.columns if c not in skip]
va = (T["date"] == T["date"].max()).to_numpy(); y = T["watched"].to_numpy().astype(np.float32)
Xn = T.select(nums).to_numpy().astype(np.float32); Sn = S.select(nums).to_numpy().astype(np.float32)
Xn[~np.isfinite(Xn)] = np.nan; Sn[~np.isfinite(Sn)] = np.nan
flag = np.where(np.isnan(Xn).mean(0) > 0.01)[0]
qt = None if os.path.exists(f"work/cache/nn_{X2}.npz") else QuantileTransformer(n_quantiles=256, output_distribution="normal", subsample=300000, random_state=0).fit(Xn[np.random.RandomState(0).choice(len(Xn), 400000, replace=False)])
def tf(A):
    F = np.isnan(A[:, flag]).astype(np.float32); B = qt.transform(A).astype(np.float32); B[np.isnan(B)] = 0; return np.clip(np.hstack([B, F]), -5, 5)
cache = f"work/cache/nn_{X2}.npz"
if os.path.exists(cache):
    z = np.load(cache); Xn, Sn = z["Xn"], z["Sn"]
else:
    Xn, Sn = tf(Xn), tf(Sn); np.savez(cache, Xn=Xn, Sn=Sn)
Xc = (T.select(cats).to_numpy() + 1).astype(np.int64); Sc = (S.select(cats).to_numpy() + 1).astype(np.int64); card = [meta["cat_info"][c]["vocab"] + 1 for c in cats]
ids = S["id"]; del T, S; log(f"nums {Xn.shape[1]} cats {len(cats)} val rows {va.sum()}")
dev = "cuda"
class Net(nn.Module):
    def __init__(s, d, card, k=8):
        super().__init__()
        s.emb = nn.ModuleList([nn.Embedding(c, min(32, int(4 * c ** 0.25) + 2)) for c in card]); de = sum(e.embedding_dim for e in s.emb)
        s.bn = nn.BatchNorm1d(d); s.trunk = nn.Sequential(nn.Linear(d + de, W), nn.SiLU(), nn.Dropout(DO), nn.Linear(W, W), nn.SiLU(), nn.Dropout(DO), nn.Linear(W, W // 2), nn.SiLU(), nn.Dropout(DO))
        s.heads = nn.Linear(W // 2, k); s.edrop = nn.Dropout(0.1)
    def forward(s, xn, xc):
        e = s.edrop(torch.cat([m(xc[:, i]) for i, m in enumerate(s.emb)], 1)); return s.heads(s.trunk(torch.cat([s.bn(xn), e], 1)))
SOFT = float(os.environ.get("SOFT", 0)); ysoft = ((1 - SOFT) * y + SOFT * np.load(os.environ["TEACHER"])).astype(np.float32) if SOFT else y
def fit(tr_idx, epochs, eval_idx=None):
    net = Net(Xn.shape[1], card).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=float(os.environ.get("WD", 1e-4))); bs = int(os.environ.get("BS", 4096))
    steps = epochs * (len(tr_idx) // bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, float(os.environ.get("LR", 2e-3)), total_steps=steps, pct_start=0.1)
    xn, xc, yt = torch.from_numpy(Xn).to(dev), torch.from_numpy(Xc).to(dev), torch.from_numpy(ysoft).to(dev); tri = torch.from_numpy(tr_idx).to(dev); hist = []
    for ep in range(epochs):
        net.train(); perm = tri[torch.randperm(len(tri), device=dev)]
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(xn[b], xc[b])
            loss = nn.functional.binary_cross_entropy_with_logits(o.float(), yt[b][:, None].expand(-1, o.shape[1])); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        if eval_idx is not None:
            p = pred(net, xn, xc, eval_idx); a = roc_auc_score(y[eval_idx], p); hist.append(a); log(f"ep {ep + 1}/{epochs} val AUC {a:.5f}")
    return net, hist
def pred(net, xn, xc, idx):
    net.eval(); o = []; idx = torch.as_tensor(idx, device=dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 16384): o.append(torch.sigmoid(net(xn[idx[i:i + 16384]], xc[idx[i:i + 16384]]).float()).mean(1).cpu())
    return torch.cat(o).numpy()
tri, vai = np.where(~va)[0], np.where(va)[0]
if os.environ.get("VALDAY"):                    # rolling fold on the cached full-table arrays: train days < VALDAY, validate on VALDAY
    _dd = pl.read_ipc("work/cache/train.feather", columns=["date"])["date"].to_numpy(); _vd = np.datetime64(os.environ["VALDAY"]); tri, vai = np.where(_dd < _vd)[0], np.where(_dd == _vd)[0]
    if os.environ.get("SKIPDAY"): tri = tri[_dd[tri] != np.datetime64(os.environ["SKIPDAY"])]   # gap fold
net, hist = fit(tri, EP, vai); p = pred(net, torch.from_numpy(Xn).to(dev), torch.from_numpy(Xc).to(dev), vai); np.save(f"{out}/val_pred.npy", p); log(f"VAL AUC {roc_auc_score(y[vai], p):.5f} best_ep {int(np.argmax(hist)) + 1}")
if full:
    net, _ = fit(np.arange(len(y)), EP); net.eval()
    xs, cs = torch.from_numpy(Sn).to(dev), torch.from_numpy(Sc).to(dev); ps = pred(net, xs, cs, np.arange(len(Sn)))
    np.save(f"{out}/test_pred.npy", ps); pl.DataFrame({"id": ids, "watched": ps}).write_csv(f"subs/{name}.csv"); log(f"wrote subs/{name}.csv mean {ps.mean():.4f}")
