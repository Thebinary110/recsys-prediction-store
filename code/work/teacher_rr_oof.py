"""Second teacher for distillation: out-of-fold predictions of the request re-ranker on TRAIN rows (4 folds grouped by
user, same hash as teacher_oof.py so the two teachers share folds). Train rows only; the test file is not read.
-> work/cache/teacher_rr_oof.npy and the rank-averaged teacher work/cache/teacher2_oof.npy."""
import polars as pl, numpy as np, torch, torch.nn as nn, os
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
torch.manual_seed(0); np.random.seed(0); dev = "cuda"; D, NL, DO, L, EP = 256, 2, 0.3, 32, 4
Xn = np.load("work/cache/nn_x2.npz")["Xn"]
d = pl.read_ipc("work/cache/train_x6xr.feather"); c = [k for k in d.columns if k.startswith(("xr_", "xs_"))]; A = d.select(c).to_numpy().astype(np.float32); del d
A = np.sign(A) * np.log1p(np.abs(A)); A = np.clip(np.nan_to_num((A - np.nanmean(A, 0)) / (np.nanstd(A, 0) + 1e-6)), -6, 6); Xn = np.hstack([Xn, A]); del A
raw = pl.read_parquet("data/train.parquet", columns=["request_id", "feature5", "watched"]); y = raw["watched"].to_numpy().astype(np.float32)
ufold = (raw["feature5"].hash(seed=11) % 4).to_numpy()
code = raw["request_id"].cast(pl.Categorical).to_physical().to_numpy(); order = np.argsort(code, kind="stable"); cs = code[order]
start = np.r_[0, np.flatnonzero(np.diff(cs)) + 1]; n = np.diff(np.r_[start, len(cs)]); G = np.full((len(start), L), -1, np.int64)
pos = np.arange(len(cs)) - np.repeat(start, n); keep = pos < L; G[np.repeat(np.arange(len(start)), n)[keep], pos[keep]] = order[keep]
gfold = ufold[G[:, 0]]                                  # a request belongs to one user
class Net(nn.Module):
    def __init__(s, d_in):
        super().__init__(); s.bn = nn.BatchNorm1d(d_in); s.enc = nn.Sequential(nn.Linear(d_in, 1024), nn.SiLU(), nn.Dropout(DO), nn.Linear(1024, D), nn.SiLU(), nn.Dropout(DO))
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 2 * D, DO, batch_first=True, norm_first=True), NL, enable_nested_tensor=False)
        s.cnt = nn.Embedding(L + 1, D); s.head = nn.Sequential(nn.Linear(2 * D, D), nn.SiLU(), nn.Dropout(DO), nn.Linear(D, 1))
    def forward(s, x, m):
        b, l, _ = x.shape; h = s.enc(s.bn(x.reshape(b * l, -1))).reshape(b, l, -1); cc = s.tr(h + s.cnt(m.sum(1))[:, None, :], src_key_padding_mask=~m); return s.head(torch.cat([h, cc], 2)).squeeze(2)
X = torch.from_numpy(Xn).to(dev); yt = torch.from_numpy(y).to(dev); oof = np.zeros(len(y), np.float32)
for k in range(4):
    Gt = torch.from_numpy(G[gfold != k]).to(dev); net = Net(Xn.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3); bs = 512
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=EP * (len(Gt) // bs), pct_start=0.1)
    for ep in range(EP):
        net.train(); perm = torch.randperm(len(Gt), device=dev)
        for i in range(0, len(perm) - bs + 1, bs):
            g = Gt[perm[i:i + bs]]; m = g >= 0; gi = g.clamp(min=0)
            with torch.autocast("cuda", dtype=torch.bfloat16): o = net(X[gi], m)
            loss = nn.functional.binary_cross_entropy_with_logits(o.float()[m], yt[gi][m]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    net.eval(); Gv = G[gfold == k]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(Gv), 1024):
            g = torch.from_numpy(Gv[i:i + 1024]).to(dev); m = g >= 0; p = torch.sigmoid(net(X[g.clamp(min=0)], m).float()); oof[g[m].cpu().numpy()] = p[m].cpu().numpy()
    rows = Gv[Gv >= 0]; print("fold", k, roc_auc_score(y[rows], oof[rows]), flush=True); del net, Gt; torch.cuda.empty_cache()
print("re-ranker OOF AUC", roc_auc_score(y, oof)); np.save("work/cache/teacher_rr_oof.npy", oof)
t1 = np.load("work/cache/teacher_oof.npy")
for w in (0.0, 0.2, 0.3, 0.4):
    b = (1 - w) * rankdata(t1) / len(y) + w * rankdata(oof) / len(y); print("blend w", w, round(roc_auc_score(y, b), 5))
