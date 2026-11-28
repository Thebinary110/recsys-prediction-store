"""Global AUC error decomposition (USER plan). Which positive-negative comparisons does the row-only ensemble get wrong, and which of those could a
row-only model ever fix? Validation: 28 Oct 00-17 h, lockbox excluded; all models trained on 25-27 Oct (1,044,697 rows).
 ROW  = eligible ensemble (candWHA weights over the fold-28 members: novec, nn3, distilled xgb3 / xgb5 / nn3, HistGBM, AutoGluon)
 SIZE = ROW score with the request's row count added as one known number (ROW logit-rank minus fitted log-size effect) -> what ONE cross-row fact buys
 TEACH= cross-row xgb 3-seed bag (runs/XR_x8_s*_28), the non-eligible member
1 - AUC = share of (watched row, unwatched row) pairs ranked the wrong way. Every table below splits that pair mass."""
import sys, os, numpy as np, polars as pl
src = open("loop/wopt2.py").read(); sys.argv = ["x", "pool"]; exec(src[:src.index("K = list(WC)")])
out = open("analysis/auc_decomp.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()
WA = dict(t15=.25, n3=.05, dx3=.15, dx5=.05, dn3=.1, hx=.2, ag=.2); M, y, rq = members("28", swap="hx=hgb,ag=ag"); row = sum(w * M[k] for k, w in WA.items())
v = d == np.datetime64("2026-10-28"); keep = ~lb; n = v.sum(); R = lambda r: rankdata(np.load(f"runs/{r}/val_pred.npy")) / n; teach = np.mean([R(f"XR_x8_s{k}_28") for k in range(3)], 0)[keep]
raw = pl.read_parquet("data/train.parquet", columns=["feature18", "feature5", "feature1"]); trm = d < np.datetime64("2026-10-28")
sn = lambda c: raw[c].filter(pl.Series(v)).is_in(raw[c].filter(pl.Series(trm)).drop_nulls().unique().implode()).fill_null(False).to_numpy()[keep]
sp, su = sn("feature18"), sn("feature5"); hr = raw["feature1"].dt.hour().to_numpy()[v][keep]
X = pl.concat([pl.read_ipc("work/cache/train.feather", columns=["feature54"]), pl.read_ipc("work/cache/train_x10xr.feather", columns=["xr_req_n"])], how="horizontal").filter(pl.Series(v)).filter(pl.Series(keep)); size = X["xr_req_n"].to_numpy(); f54 = X["feature54"].to_numpy()
lgt = lambda r: np.log(np.clip(r, 1e-6, 1 - 1e-6) / (1 - np.clip(r, 1e-6, 1 - 1e-6)))
T27 = pl.read_ipc("work/cache/train.feather", columns=["date", "watched"]); q27 = pl.read_ipc("work/cache/train_x10xr.feather", columns=["xr_req_n"])["xr_req_n"].to_numpy()[trm]; y27 = T27["watched"].to_numpy()[trm]
rate = np.array([y27[q27 == s].mean() if (q27 == s).sum() > 200 else np.nan for s in range(0, 26)]); eff = lgt(np.nan_to_num(rate, nan=np.nanmin(rate)))     # log-odds of watching by request size, learned on 25-27 Oct
pr = pl.read_ipc("work/cache/train.feather", columns=["watched"]); szs = rankdata(row) / len(row); sizem = lgt(szs) * 0.55 + eff[np.clip(size.astype(int), 0, 25)]   # ROW evidence + size prior (weight .55 = slope of logit(rank) vs log-odds, fitted below)
yp, yn = y == 1, y == 0; NP, NN = yp.sum(), yn.sum(); auc = lambda s, a=None, b=None: roc_auc_score(y if a is None else np.r_[np.ones(a.sum()), np.zeros(b.sum())], s if a is None else np.r_[s[a], s[b]])
best = max((roc_auc_score(y, lgt(szs) * w + eff[np.clip(size.astype(int), 0, 25)]), w) for w in (.3, .4, .55, .7, .85, 1.0)); sizem = lgt(szs) * best[1] + eff[np.clip(size.astype(int), 0, 25)]
P(f"validation rows {len(y)} | watched {NP} | unwatched {NN} | pairs {NP * NN:.3e}")
P(f"AUC  ROW {auc(row):.5f} (wrong pairs {1 - auc(row):.4f}) | SIZE {auc(sizem):.5f} ({1 - auc(sizem):.4f}; evidence weight {best[1]}) | TEACH {auc(teach):.5f} ({1 - auc(teach):.4f})")
rng = np.random.default_rng(0); NS = 30_000_000; ip = np.where(yp)[0][rng.integers(0, NP, NS)]; ineg = np.where(yn)[0][rng.integers(0, NN, NS)]
wr, ws, wt = row[ip] < row[ineg], sizem[ip] < sizem[ineg], teach[ip] < teach[ineg]; same = rq[ip] == rq[ineg]
P(f"\n== 1. who gets which pair wrong ({NS:.0e} sampled pairs; shares of ALL pairs)")
P(f"ROW wrong {wr.mean():.4f} = TEACH also wrong {np.mean(wr & wt):.4f} + TEACH right {np.mean(wr & ~wt):.4f}   |   ROW right but TEACH wrong {np.mean(~wr & wt):.4f}")
P(f"of the pairs ROW gets wrong: fixed by knowing request size alone {np.mean(wr & ~ws) / wr.mean():.3f}; fixed by the full cross-row model {np.mean(wr & ~wt) / wr.mean():.3f}; wrong for every model {np.mean(wr & ws & wt) / wr.mean():.3f}")
P(f"new errors introduced: by SIZE {np.mean(~wr & ws):.4f}, by TEACH {np.mean(~wr & wt):.4f}")
P(f"\n== 2. same request vs different requests")
P(f"same-request pairs: share of all pairs {same.mean():.6f}; ROW wrong {wr[same].mean() if same.sum() else float('nan'):.4f}, TEACH wrong {wt[same].mean() if same.sum() else float('nan'):.4f} (n sampled {same.sum()})")
ok = np.zeros(len(y), bool); u, inv, cnt = np.unique(rq, return_inverse=True, return_counts=True); possum = np.bincount(inv, y, len(u)); mixed = (possum > 0) & (possum < cnt); mr = mixed[inv]
def within(s):
    o = np.lexsort((s, inv)); si, yi, gi = s[o], y[o], inv[o]; w = c = 0
    st = np.r_[0, np.cumsum(cnt)]
    for g in np.where(mixed)[0]:
        a = slice(st[g], st[g + 1]); p_, n_ = si[a][yi[a] == 1], si[a][yi[a] == 0]; c += len(p_) * len(n_); w += (p_[:, None] < n_[None, :]).sum()
    return w / c, c
wrow, c1 = within(row); wte, _ = within(teach)
P(f"exact within-request pairs (requests holding both a watched and an unwatched row: {mixed.sum()} of {len(u)}; {c1} pairs): ROW wrong {wrow:.4f}, TEACH wrong {wte:.4f}")
P(f"\n== 3. request size of the watched row (rows) x request size of the unwatched row (columns): share of ROW's wrong pairs | ROW wrong rate / TEACH wrong rate in the cell")
bk = lambda s: np.digitize(s, [2, 3, 5, 8, 12]); BN = ["1", "2", "3-4", "5-7", "8-11", "12+"]; bp, bn_ = bk(size[ip]), bk(size[ineg])
P("          " + "".join(f"{b:>22s}" for b in BN))
for i in range(6):
    P(f"  pos {BN[i]:5s}" + "".join((lambda m: f"  {np.mean(wr & m) / wr.mean():5.3f} | {wr[m].mean():.3f}/{wt[m].mean():.3f}" if m.sum() > 2000 else "                    --")( (bp == i) & (bn_ == j)) for j in range(6)))
P(f"same size bucket: share of pairs {np.mean(bp == bn_):.3f}, share of ROW's wrong pairs {np.mean(wr & (bp == bn_)) / wr.mean():.3f}; ROW wrong {wr[bp == bn_].mean():.4f} vs TEACH wrong {wt[bp == bn_].mean():.4f}")
P(f"watched row in a LARGER request than the unwatched row: share of pairs {np.mean(size[ip] > size[ineg]):.3f}, ROW wrong {wr[size[ip] > size[ineg]].mean():.4f}, share of ROW's wrong pairs {np.mean(wr & (size[ip] > size[ineg])) / wr.mean():.3f}, TEACH wrong {wt[size[ip] > size[ineg]].mean():.4f}")
P(f"watched row in a SMALLER request: share of pairs {np.mean(size[ip] < size[ineg]):.3f}, ROW wrong {wr[size[ip] < size[ineg]].mean():.4f}, share of ROW's wrong pairs {np.mean(wr & (size[ip] < size[ineg])) / wr.mean():.3f}, TEACH wrong {wt[size[ip] < size[ineg]].mean():.4f}")
P(f"\n== 4. AUC among rows of ONE request size (size carries no information there): ROW / TEACH")
for i in range(6):
    m = bk(size) == i; P(f"  size {BN[i]:5s} rows {m.sum():7d} watch rate {y[m].mean():.4f} | ROW {roc_auc_score(y[m], row[m]):.4f} TEACH {roc_auc_score(y[m], teach[m]):.4f} gap {roc_auc_score(y[m], teach[m]) - roc_auc_score(y[m], row[m]):+.4f}")
wavg = lambda s: sum((bk(size) == i).sum() * roc_auc_score(y[bk(size) == i], s[bk(size) == i]) for i in range(6)) / len(y); P(f"  row-weighted mean: ROW {wavg(row):.4f} TEACH {wavg(teach):.4f}")
P(f"\n== 5. by row group: watched rows of the group vs ALL unwatched rows (are its positives ranked too low?) and unwatched rows of the group vs ALL watched rows (are its negatives ranked too high?); ROW wrong rate, TEACH in brackets")
for nm, gcol, names in (("post", sp.astype(int), ["unseen", "seen"]), ("user", su.astype(int), ["unseen", "seen"]), ("hour", hr // 6, ["00-05", "06-11", "12-17"]), ("feature54 fifth", np.digitize(f54, np.nanquantile(f54, [.2, .4, .6, .8])), ["1 low", "2", "3", "4", "5 high"]), ("request size", bk(size), BN)):
    for g, gn in enumerate(names):
        mp, mn = gcol[ip] == g, gcol[ineg] == g; P(f"  {nm:16s} {gn:7s} rows {np.mean(gcol == g):.3f} watch rate {y[gcol == g].mean():.4f} | its positives: {wr[mp].mean():.4f} ({wt[mp].mean():.4f}), share of ROW errors {np.mean(wr & mp) / wr.mean():.3f} | its negatives: {wr[mn].mean():.4f} ({wt[mn].mean():.4f}), share {np.mean(wr & mn) / wr.mean():.3f}")
P(f"\n== 6. score distance of ROW's wrong pairs (how far apart the two rows were ranked; rank units 0-1)")
dist = np.abs(szs[ip] - szs[ineg]); 
for lo, hi in ((0, .05), (.05, .15), (.15, .3), (.3, .5), (.5, 1.01)):
    m = wr & (dist >= lo) & (dist < hi); P(f"  distance {lo:.2f}-{hi:.2f}: share of ROW's wrong pairs {m.sum() / wr.sum():.3f} | TEACH fixes {np.mean(~wt[m]):.3f} | size alone fixes {np.mean(~ws[m]):.3f}")
P("\nDONE")
