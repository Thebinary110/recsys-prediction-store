"""NON-ELIGIBLE TRACK: ExcelFormer (pytorch-frame 0.2.5, PyG team) on the cross-row feature set x10xr.
Columns: top K by LightGBM gain on a training-days subsample (validation day excluded), rank-gauss transformed with
train quantiles (NaN -> 0). Library pieces used: Dataset/materialize, MutualInformationSort, ExcelFormer.
Usage: train_excelformer.py <name> [full]; env K, CH, LAYERS, HEADS, EPOCHS, BS, LR."""
import polars as pl, numpy as np, pandas as pd, torch, torch.nn.functional as F, lightgbm as lgb, sys, os, json, datetime as dt
from sklearn.metrics import roc_auc_score
from scipy.special import ndtri
import torch_frame
from torch_frame.data import Dataset
from torch_frame.transforms import MutualInformationSort
from torch_frame.nn.models import ExcelFormer
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
name = sys.argv[1]; full = len(sys.argv) > 2; out = f"runs/{name}"; os.makedirs(out, exist_ok=True)
E = lambda k, d: type(d)(os.environ.get(k, d))
K, CH, NL, NH, EP, BS, LR = E("K", 256), E("CH", 64), E("LAYERS", 4), E("HEADS", 4), E("EPOCHS", 6), E("BS", 2048), E("LR", 1e-3)
if os.environ.get("MEMFRAC"): torch.cuda.set_per_process_memory_fraction(float(os.environ["MEMFRAC"]))   # hard ceiling on this process's GPU-side (unified) memory
SEED = E("SEED", 0); torch.manual_seed(SEED); np.random.seed(SEED); dev = "cuda"
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"}
_sp = "work/cache/xf_cols.json" if not os.environ.get("VALDAY") else f"work/cache/xf_cols_{os.environ['VALDAY']}.json"
WANT = set(json.load(open(_sp))[:K]) | {"watched", "date", "id"} if os.path.exists(_sp) and len(json.load(open(_sp))) >= K else None   # lean load: only the K ranked columns
def load(n):
    fa, fb = f"work/cache/{n}.feather", f"work/cache/{n}_x10xr.feather"; ca = list(pl.read_ipc_schema(fa)); have = set(ca); cb = [c for c in pl.read_ipc_schema(fb) if c not in have]
    if WANT: ca = [c for c in ca if c in WANT]; cb = [c for c in cb if c in WANT]
    return pl.concat([pl.read_ipc(fa, columns=ca), pl.read_ipc(fb, columns=cb)], how="horizontal")
T = load("train"); y = T["watched"].to_numpy().astype(np.float32); dd = T["date"].to_numpy(); vd = np.datetime64(os.environ["VALDAY"]) if os.environ.get("VALDAY") else dd.max(); va = dd == vd
cols = [c for c in T.columns if c not in drop]
sel_path = "work/cache/xf_cols.json" if not os.environ.get("VALDAY") else f"work/cache/xf_cols_{os.environ['VALDAY']}.json"   # column ranking uses only days before the validation day
if os.path.exists(sel_path) and len(json.load(open(sel_path))) >= K:
    keep = json.load(open(sel_path))[:K]
else:                                                    # feature ranking on training days only
    ix = np.random.RandomState(1).choice(np.where(dd < vd)[0], min(400000, int((dd < vd).sum())), replace=False)
    m = lgb.train(dict(objective="binary", learning_rate=0.08, num_leaves=127, min_child_samples=200, colsample_bytree=0.3, verbose=-1, num_threads=18),
                  lgb.Dataset(T[ix].select(cols).to_numpy().astype(np.float32), y[ix]), 300)
    g = m.feature_importance("gain"); order = [cols[i] for i in np.argsort(-g) if g[i] > 0]; json.dump(order, open(sel_path, "w")); keep = order[:K]
log(f"columns {len(keep)} of {len(cols)}; top 8: {keep[:8]}")
Xtr = T.select(keep).to_numpy().astype(np.float32); del T
q = np.linspace(0.001, 0.999, 201); Qs = np.nanquantile(Xtr[np.random.RandomState(0).choice(len(Xtr), 300000, replace=False)], q, axis=0)
def rg(M):
    O = np.zeros(M.shape, np.float32)
    for j in range(M.shape[1]):
        v = M[:, j]; f = np.isfinite(v); qj, idx = np.unique(Qs[:, j], return_index=True)
        if len(qj) > 1: O[f, j] = ndtri(np.clip(np.interp(v[f], qj, q[idx]), 0.001, 0.999))
    return O
Xtr = rg(Xtr)
df = pd.DataFrame(Xtr, columns=keep); df["y"] = y.astype(int); del Xtr
ds = Dataset(df, col_to_stype={**{c: torch_frame.numerical for c in keep}, "y": torch_frame.categorical}, target_col="y").materialize()
tf = ds.tensor_frame; tri, vai = np.where(dd < vd)[0], np.where(va)[0]
mis = MutualInformationSort(task_type=torch_frame.TaskType.BINARY_CLASSIFICATION)
mis.fit(tf[torch.from_numpy(np.random.RandomState(2).choice(tri, 200000, replace=False))], ds.col_stats); tf = mis(tf)
log(f"materialized {tf.num_rows} rows, {tf.num_cols} cols; mutual-information sort done")
def make():
    return ExcelFormer(in_channels=CH, out_channels=1, num_cols=tf.num_cols, num_layers=NL, num_heads=NH, col_stats=mis.transformed_stats,
                       col_names_dict=tf.col_names_dict, diam_dropout=0.3, aium_dropout=0.0, residual_dropout=0.0, mixup=None).to(dev)
def predict(net, tfx, idx):
    net.eval(); o = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 16384):
            o.append(torch.sigmoid(net(tfx[torch.from_numpy(idx[i:i + 16384])].to(dev)).float()).squeeze(1).cpu())
    return torch.cat(o).numpy()
def fit(idx, vidx=None):
    net = make(); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4); steps = EP * (len(idx) // BS)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.1); yt = torch.from_numpy(y); hist = []
    for ep in range(EP):
        net.train(); perm = np.random.permutation(idx); tl = 0.0
        for i in range(0, len(perm) - BS + 1, BS):
            b = torch.from_numpy(perm[i:i + BS]); xb = tf[b].to(dev); yb = yt[b].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(net(xb).float().squeeze(1), yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step(); tl += loss.item()
        msg = f"ep {ep + 1}/{EP} loss {tl / max(1, len(perm) // BS):.4f}"
        if vidx is not None:
            a = roc_auc_score(y[vidx], predict(net, tf, vidx)); hist.append(a); msg += f" val AUC {a:.5f}"
        log(msg)
    return net, hist
if not os.environ.get("SKIPVAL"):
    net, hist = fit(tri, vai); p = predict(net, tf, vai); np.save(f"{out}/val_pred.npy", p); log(f"VAL AUC {roc_auc_score(y[vai], p):.5f} best_ep {int(np.argmax(hist)) + 1}")
if full:
    net, _ = fit(np.arange(len(y))); torch.save(net.state_dict(), f"{out}/model_full.pt"); log("saved model_full.pt"); S = load("test"); ids = S["id"]
    dfs = pd.DataFrame(rg(S.select(keep).to_numpy().astype(np.float32)), columns=keep); dfs["y"] = 0
    tfs = mis(Dataset(dfs, col_to_stype={**{c: torch_frame.numerical for c in keep}, "y": torch_frame.categorical}, target_col="y").materialize(col_stats=ds.col_stats).tensor_frame)
    ps = predict(net, tfs, np.arange(len(dfs))); np.save(f"{out}/test_pred.npy", ps); pl.DataFrame({"id": ids, "watched": ps}).write_csv(f"subs/{name}.csv"); log(f"wrote subs/{name}.csv")
