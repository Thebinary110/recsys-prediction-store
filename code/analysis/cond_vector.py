"""Conditional vector-similarity investigation (USER plan, analysis first; no new columns, no model fits).
Question: does the compact research model (novec xgb 3-seed) leave a systematic error that depends JOINTLY on a vector similarity s and a
conditioning row feature c, beyond what s alone and c alone explain?
For each pair (s in 182 dot/cos columns, c in the 9 named row features): rows of a validation day are put in an 8 x 5 grid of quantile bins
(bin edges fixed on the training days). Per cell: sum of residuals (y - p) and its variance sum p(1-p). The additive part (row + column effects) is
removed, leaving interaction z-scores. Evidence = (a) interaction chi2/df on each day (1 = noise), (b) REPLICATION: correlation of the 40-cell
z-maps between 27 Oct (model trained on 25-26) and 28 Oct (model trained on 25-27, lockbox rows excluded). The two days are independent tests.
A permutation reference (conditioner bins shuffled within day) gives the chance level for the same statistics."""
import polars as pl, numpy as np, itertools
out = open("analysis/cond_vector.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()
CN = ["feature54", "feature493", "feature418", "feature419", "feature515", "feature503", "feature507", "feature502", "feature506"]
x2s = [c for c in pl.read_ipc_schema("work/cache/train_x2.feather") if c[:4] in ("dot_", "cos_")]
A = pl.read_ipc("work/cache/train.feather", columns=["date", "watched"] + CN); d = A["date"].to_numpy(); y = A["watched"].to_numpy().astype(np.float64); C = A.select(CN).to_numpy().astype(np.float32); del A
S = pl.read_ipc("work/cache/train_x2.feather", columns=x2s).to_numpy().astype(np.float32)
D = lambda s: np.datetime64(f"2026-10-{s}"); lb = np.load("loop/lockbox_28.npy"); day = {}
for f in ("27", "28"):
    v = np.where(d == D(f))[0]; p = np.mean([np.load(f"runs/L_novec_s{k}_{f}/val_pred.npy") for k in range(3)], 0).astype(np.float64)
    if f == "28": v, p = v[~lb], p[~lb]
    day[f] = (v, y[v] - p, p * (1 - p))
tr = d < D("27"); NS, NC = 8, 5
def binner(col, n):
    f = np.isfinite(col[tr]); e = np.unique(np.quantile(col[tr][f][::5], np.linspace(0, 1, n + 1)[1:-1])); return lambda a: np.where(np.isfinite(a), np.searchsorted(e, a, side="right"), n - 1).clip(0, n - 1)
def zmap(bs, bc, r, w):
    k = bs * NC + bc; R = np.bincount(k, r, NS * NC).reshape(NS, NC); V = np.bincount(k, w, NS * NC).reshape(NS, NC); N = np.bincount(k, minlength=NS * NC).reshape(NS, NC).astype(float)
    tot = R.sum() / N.sum(); ri = R.sum(1) / np.maximum(N.sum(1), 1); cj = R.sum(0) / np.maximum(N.sum(0), 1); E = N * (ri[:, None] + cj[None, :] - tot)   # additive expectation
    z = (R - E) / np.sqrt(np.maximum(V, 1e-9)); ok = N >= 300; return z, ok, R / np.maximum(N, 1), N
CB = {f: [binner(C[:, j], NC)(C[day[f][0], j]) for j in range(len(CN))] for f in day}; rng = np.random.default_rng(0); rows = []; null = []
for i, s in enumerate(x2s):
    bn = binner(S[:, i], NS); bs = {f: bn(S[day[f][0], i]) for f in day}
    for j, c in enumerate(CN):
        z = {}; 
        for f in day: z[f] = zmap(bs[f], CB[f][j], day[f][1], day[f][2])
        ok = z["27"][1] & z["28"][1]
        if ok.sum() < 20: continue
        chi = [float((z[f][0][ok] ** 2).mean()) for f in ("27", "28")]; rep = float(np.corrcoef(z["27"][0][ok], z["28"][0][ok])[0, 1])
        rows.append(dict(sim=s, cond=c, chi27=chi[0], chi28=chi[1], rep=rep, maxz=float(np.abs(z["28"][0][ok]).max()), cells=int(ok.sum())))
        if i % 6 == 0:                                       # permutation reference on a sixth of the pairs
            zp = {f: zmap(bs[f], rng.permutation(CB[f][j]), day[f][1], day[f][2]) for f in day}; okp = zp["27"][1] & zp["28"][1]
            null.append((float((zp["27"][0][okp] ** 2).mean()), float((zp["28"][0][okp] ** 2).mean()), float(np.corrcoef(zp["27"][0][okp], zp["28"][0][okp])[0, 1])))
T = pl.DataFrame(rows); T.write_csv("analysis/cond_vector.csv"); nl = np.array(null)
P(f"pairs tested {len(T)} (182 similarity columns x 9 conditioners, 8 x 5 cells) | validation rows 27 Oct {len(day['27'][0])}, 28 Oct {len(day['28'][0])} (lockbox excluded)")
P(f"permutation reference ({len(nl)} pairs): interaction chi2/df median {np.median(nl[:, :2]):.2f}, 99th pct {np.quantile(nl[:, :2], .99):.2f}; replication corr median {np.median(nl[:, 2]):+.2f}, 95th {np.quantile(nl[:, 2], .95):+.2f}, 99th {np.quantile(nl[:, 2], .99):+.2f}, max {nl[:, 2].max():+.2f}")
P(f"observed: chi2/df median 27 Oct {T['chi27'].median():.2f}, 28 Oct {T['chi28'].median():.2f}; replication corr median {T['rep'].median():+.2f}, 95th {T['rep'].quantile(.95):+.2f}, 99th {T['rep'].quantile(.99):+.2f}, max {T['rep'].max():+.2f}")
thr = float(np.quantile(nl[:, 2], .99)); c99 = float(np.quantile(nl[:, :2], .99)); ev = T.filter((pl.col("rep") > max(thr, 0.5)) & (pl.col("chi27") > c99) & (pl.col("chi28") > c99))
P(f"pairs with independent evidence (replication corr > max(null 99th {thr:.2f}, 0.50) AND chi2/df > null 99th {c99:.2f} on BOTH days): {len(ev)} of {len(T)} (expected by chance ~{len(T) * 0.01 * 0.01 * 0.01:.3f})")
P("\nby conditioner: median chi2/df (27 / 28), median replication, pairs with evidence")
for c in CN:
    t = T.filter(pl.col("cond") == c); P(f"  {c:11s} chi2/df {t['chi27'].median():.2f} / {t['chi28'].median():.2f} | replication median {t['rep'].median():+.2f} max {t['rep'].max():+.2f} | evidence {len(ev.filter(pl.col('cond') == c))}")
P("\ntop 25 pairs by replication:"); [P(f"  {r['sim']:28s} x {r['cond']:11s} chi2/df {r['chi27']:.2f} / {r['chi28']:.2f} replication {r['rep']:+.2f} max |z| {r['maxz']:.1f}") for r in T.sort("rep", descending=True).head(25).iter_rows(named=True)]
P("\nnamed similarity pairs:")
for s in ("cos_feature32_feature43", "dot_feature32_feature43", "dot_feature30_feature46", "cos_feature30_feature46"):
    for r in T.filter(pl.col("sim") == s).sort("rep", descending=True).iter_rows(named=True): P(f"  {r['sim']:26s} x {r['cond']:11s} chi2/df {r['chi27']:.2f} / {r['chi28']:.2f} replication {r['rep']:+.2f}")
P("\nDONE")
