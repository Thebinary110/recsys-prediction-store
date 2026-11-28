"""ELIGIBLE TRACK: TabM (yandex-research `tabm` 0.0.3, parameter-efficient ensemble of k MLPs) on the row-only features
of xgb3 (lgb3 numeric + embedding similarities + time-aware encodings, quantile-normal transformed: work/cache/nn_x2.npz)
plus low-cardinality categorical columns (vocab <= CATMAX, one-hot inside TabM). Hard labels only.
Each of the k members is trained with its own BCE; the prediction is the mean of the members' probabilities.
Usage: train_tabm.py <name> [full]; env VALDAY (validation day, train on earlier days; default last day), K, EPOCHS,
BS, LR, WD, DROPOUT, CATMAX, NOTEN (1 = drop the drifting ten_* count columns), SOFT + TEACHER (distillation), SKIPDAY (gap fold), X2 (nn cache)."""
import polars as pl, numpy as np, torch, torch.nn.functional as F, json, sys, os, datetime as dt
from sklearn.metrics import roc_auc_score
import tabm
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; full = len(sys.argv) > 2; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
E = lambda k, d: type(d)(os.environ.get(k, d))
KM, EP, BS, LR, WD, DO, CATMAX, NOTEN = E("K", 32), E("EPOCHS", 6), E("BS", 4096), E("LR", 1e-3), E("WD", 3e-4), E("DROPOUT", 0.15), E("CATMAX", 250), E("NOTEN", 1)
torch.manual_seed(E("SEED", 0)); np.random.seed(E("SEED", 0)); dev = "cuda"
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
meta = json.load(open("work/cache/meta.json"))
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched"] + meta["strs"]); S = pl.read_ipc("work/cache/test.feather", columns=["id"] + meta["strs"])
z = np.load(f"work/cache/nn_{os.environ.get('X2', 'x2')}.npz"); Xn, Sn = z["Xn"], z["Sn"]   # X2=x2g -> gap-fold cache (same columns)
# column names of nn_x2.npz = numeric columns of train.feather + x2 (minus strings/ids) + NaN flags, as built in train_nn.py
base = [c for c in pl.read_ipc_schema("work/cache/train.feather") if c not in {"watched", "date", "request_id", "id", "wday"} | set(meta["strs"])]
x2c = list(pl.read_ipc_schema("work/cache/train_x2.feather")); names = base + x2c
if NOTEN and len(names) <= Xn.shape[1]:
    keepc = [i for i, c in enumerate(names) if not c.startswith("ten_")] + list(range(len(names), Xn.shape[1])); Xn, Sn = Xn[:, keepc], Sn[:, keepc]
cats = [c for c in meta["strs"] if c != "feature5" and 1 < meta["cat_info"][c]["vocab"] <= CATMAX]; card = [meta["cat_info"][c]["vocab"] + 1 for c in cats]
Xc = (T.select(cats).to_numpy() + 1).astype(np.int64); Sc = (S.select(cats).to_numpy() + 1).astype(np.int64)
y = T["watched"].to_numpy().astype(np.float32); d = T["date"].to_numpy(); ids = S["id"]; del T, S
vd = np.datetime64(os.environ["VALDAY"]) if os.environ.get("VALDAY") else d.max()
tri, vai = np.where(d < vd)[0], np.where(d == vd)[0]
if os.environ.get("SKIPDAY"): tri = tri[d[tri] != np.datetime64(os.environ["SKIPDAY"])]   # gap fold
SOFT = E("SOFT", 0.0); ysoft = ((1 - SOFT) * y + SOFT * np.nan_to_num(np.load(os.environ["TEACHER"]))).astype(np.float32) if SOFT else y   # distillation targets (train rows only; teacher NaN rows are never training rows)
log(f"numeric {Xn.shape[1]} (ten_ dropped: {bool(NOTEN)}) cats {len(cats)} | train rows {len(tri)} val day {vd} rows {len(vai)} | k {KM}")
def make():
    return tabm.TabM.make(n_num_features=Xn.shape[1], cat_cardinalities=card, d_out=1, k=KM, dropout=DO).to(dev)
def predict(net, X, C, idx):
    net.eval(); o = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 16384):
            j = torch.as_tensor(idx[i:i + 16384], device=dev); o.append(torch.sigmoid(net(X[j], C[j]).float()).mean(1).squeeze(-1).cpu())
    return torch.cat(o).numpy()
def fit(idx, vidx=None):
    net = make(); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    X = torch.from_numpy(Xn).to(dev); C = torch.from_numpy(Xc).to(dev); Y = torch.from_numpy(ysoft).to(dev); ti = torch.from_numpy(idx).to(dev); hist, best = [], None
    for ep in range(EP):
        net.train(); perm = ti[torch.randperm(len(ti), device=dev)]; tl = 0.0
        for i in range(0, len(perm) - BS + 1, BS):
            b = perm[i:i + BS]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(X[b], C[b]).float().squeeze(-1)                                     # (B, k)
            loss = F.binary_cross_entropy_with_logits(o, Y[b][:, None].expand_as(o)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl += loss.item()
        msg = f"ep {ep + 1}/{EP} loss {tl / max(1, len(perm) // BS):.4f}"
        if vidx is not None:
            p = predict(net, X, C, vidx); a = roc_auc_score(y[vidx], p); hist.append(a); msg += f" val AUC {a:.5f}"
            if a >= max(hist) or E("FIXEP", 0): best = p          # FIXEP=1: keep the final epoch (no selection on the validation day)
        log(msg)
    return net, hist, best
net, hist, p = fit(tri, vai); np.save(f"{out}/val_pred.npy", p); log(f"VAL AUC {roc_auc_score(y[vai], p):.5f} (max over epochs {max(hist):.5f}, best_ep {int(np.argmax(hist)) + 1})")
if full:
    EP = int(np.argmax(hist)) + 1; del net; torch.cuda.empty_cache(); net, _, _ = fit(np.arange(len(y)))
    ps = predict(net, torch.from_numpy(Sn).to(dev), torch.from_numpy(Sc).to(dev), np.arange(len(Sn)))
    np.save(f"{out}/test_pred.npy", ps); pl.DataFrame({"id": ids, "watched": ps}).write_csv(f"subs/{name}.csv"); log(f"wrote subs/{name}.csv mean {ps.mean():.4f}")
