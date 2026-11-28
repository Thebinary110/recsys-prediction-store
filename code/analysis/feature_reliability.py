"""Feature reliability table (USER plan): for every row feature of the novec model, separate (a) how much its DISTRIBUTION moves over time from
(b) whether its RELATIONSHIP with watching moves, next to (c) how much the model relies on it. Local analysis, labels from train only.
 drift      : PSI on 10 quantile bins (+ missing bin) fixed on pooled train: 26->27, 27->28, train->test; standardised mean shift; monotone trend flag
 relation   : per bin, logit(watch rate) on day a vs day b (common hours 00-17 only), day-level shift removed; chi2 / df of the differences
              (1 = sampling noise only, >> 1 = the relationship itself moved). Pairs 26v27, 27v28.
 model use  : gain share (xgb on all train days); residual chi2/df on 28 Oct = does the model trained on days < 28 mis-predict inside the feature's bins
              (stand-in for per-day SHAP dependence: it shows where the learned use of the feature no longer fits the later day).
Writes analysis/feature_reliability.txt and .csv."""
import polars as pl, numpy as np, xgboost as xgb, datetime as dt
from sklearn.metrics import roc_auc_score
out = open("analysis/feature_reliability.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"} | set(open("loop/novec_drop.txt").read().strip().split(","))
A = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x2.feather")], how="horizontal"); feats = [c for c in A.columns if c not in drop]
d = A["date"].to_numpy(); y = A["watched"].to_numpy().astype(np.float64); X = A.select(feats).to_numpy().astype(np.float32); del A
B = pl.concat([pl.read_ipc("work/cache/test.feather"), pl.read_ipc("work/cache/test_x2.feather")], how="horizontal"); Xt = B.select(feats).to_numpy().astype(np.float32); del B
R = pl.read_parquet("data/train.parquet", columns=["feature1", "feature18"]); hr = R["feature1"].dt.hour().to_numpy(); post = R["feature18"]; td = pl.read_parquet("data/test.parquet", columns=["feature1"])["feature1"].dt.date().to_numpy()
D = lambda s: np.datetime64(f"2026-10-{s}"); m26, m27, m28 = d == D(26), d == D(27), d == D(28); ch = hr < 18
p28 = np.mean([np.load(f"runs/L_novec_s{k}_28/val_pred.npy") for k in range(3)], 0); res28 = y[m28] - p28
bst = xgb.train(dict(objective="binary:logistic", tree_method="hist", device="cuda", learning_rate=0.05, max_depth=8, min_child_weight=200, subsample=0.9, colsample_bytree=0.4, reg_lambda=20, reg_alpha=2, max_bin=256), xgb.QuantileDMatrix(X, y.astype(np.float32), max_bin=256), 500)
imp = bst.get_score(importance_type="total_gain"); tot = sum(imp.values()); gain = np.array([imp.get(f"f{j}", 0) / tot for j in range(len(feats))]); del bst
lg = lambda p: np.log(p / (1 - p))
def bins(j):
    v = X[:, j]; f = np.isfinite(v); e = np.unique(np.quantile(v[f][::7], np.linspace(0.1, 0.9, 9))) if f.sum() > 100 else np.array([0.0])
    dig = lambda a: np.where(np.isfinite(a), np.searchsorted(e, a, side="right"), len(e) + 1); return dig, len(e) + 2
def psi(a, b, nb):
    pa = np.bincount(a, minlength=nb) / len(a) + 1e-4; pb = np.bincount(b, minlength=nb) / len(b) + 1e-4; return float(((pb - pa) * np.log(pb / pa)).sum())
def relchi(ba, ya, bb, yb, nb):                             # chi2/df of per-bin logit-rate differences between two days after removing the overall shift
    na, nb_ = np.bincount(ba, minlength=nb), np.bincount(bb, minlength=nb); sa, sb = np.bincount(ba, ya, nb), np.bincount(bb, yb, nb); ok = (sa >= 20) & (sb >= 20) & (na - sa >= 20) & (nb_ - sb >= 20)
    if ok.sum() < 3: return np.nan
    ra, rb = sa[ok] / na[ok], sb[ok] / nb_[ok]; dif = lg(rb) - lg(ra); var = 1 / (na[ok] * ra * (1 - ra)) + 1 / (nb_[ok] * rb * (1 - rb)); sh = (dif / var).sum() / (1 / var).sum()
    return float((((dif - sh) ** 2) / var).sum() / (ok.sum() - 1))
def reschi(b, r, p, nb):                                    # do the model's residuals inside the bins differ from zero on the later day
    n = np.bincount(b, minlength=nb); s = np.bincount(b, r, nb); v = np.bincount(b, p * (1 - p), nb); ok = n > 500; return float(((s[ok] ** 2) / v[ok]).sum() / ok.sum())
rows = []; sdtr = np.nanstd(X[::5], 0) + 1e-9
for j, c in enumerate(feats):
    dig, nb = bins(j); b = dig(X[:, j]); bt = dig(Xt[:, j]); mu = [np.nanmean(X[m, j]) if np.isfinite(X[m, j]).any() else np.nan for m in (m26, m27, m28)] + [np.nanmean(Xt[:, j]) if np.isfinite(Xt[:, j]).any() else np.nan]
    mono = bool(np.all(np.diff(mu) > 0) or np.all(np.diff(mu) < 0)) if np.all(np.isfinite(mu)) else False
    f28 = np.isfinite(X[m28, j]); auc = roc_auc_score(y[m28][f28], X[m28, j][f28]) if f28.sum() > 1000 and np.nanstd(X[m28, j]) > 0 else np.nan
    rows.append(dict(feature=c, gain=gain[j], psi_26_27=psi(b[m26], b[m27], nb), psi_27_28=psi(b[m27], b[m28], nb), psi_train_test=psi(b, bt, nb), shift_sd=(mu[3] - np.nanmean(X[::5, j])) / sdtr[j], monotone=mono,
                     rel_26_27=relchi(b[m26 & ch], y[m26 & ch], b[m27 & ch], y[m27 & ch], nb), rel_27_28=relchi(b[m27 & ch], y[m27 & ch], b[m28 & ch], y[m28 & ch], nb), resid_28=reschi(b[m28], res28, p28, nb), auc_28=auc))
T = pl.DataFrame(rows).with_columns(pl.col("gain").rank(descending=True).alias("gain_rank"))
def act(r):
    drift = r["psi_train_test"] > 0.25; unstable = (r["rel_26_27"] or 0) > 3 and (r["rel_27_28"] or 0) > 3; used = r["gain_rank"] <= 100
    return ("drifting + unstable relation: candidate to transform / remove" if drift and unstable else "unstable relation without drift: investigate" if unstable else "drifting, relation stable: keep" if drift else "stable: keep") + ("" if used else " (little used)")
T = T.with_columns(pl.struct(T.columns).map_elements(act, return_dtype=pl.Utf8).alias("action")); T.sort("gain_rank").write_csv("analysis/feature_reliability.csv")
P(f"features {len(T)} | PSI train->test > 0.25: {(T['psi_train_test'] > 0.25).sum()} (> 0.1: {(T['psi_train_test'] > 0.1).sum()}) | monotone daily trend: {T['monotone'].sum()} | relation chi2/df > 3 on both day pairs: {((T['rel_26_27'] > 3) & (T['rel_27_28'] > 3)).sum()}")
P("reference: relation chi2/df median over all features 26v27 %.2f, 27v28 %.2f (1.0 = pure sampling noise)" % (T["rel_26_27"].median(), T["rel_27_28"].median()))
P("action counts:"); [P(f"  {n:5d}  {a}") for a, n in T.group_by("action").len().sort("len", descending=True).iter_rows()]
P("gain share by action: " + "; ".join(f"{a}: {g:.3f}" for a, g in T.group_by("action").agg(pl.col("gain").sum()).sort("gain", descending=True).iter_rows()))
fmt = lambda r: f"{r['feature']:28s} gain {r['gain']:.4f} (#{int(r['gain_rank']):3d}) | PSI 26>27 {r['psi_26_27']:.3f} 27>28 {r['psi_27_28']:.3f} tr>test {r['psi_train_test']:.3f} shift {r['shift_sd']:+.2f}sd mono {str(r['monotone'])[0]} | relation chi2/df 26v27 {r['rel_26_27']:.1f} 27v28 {r['rel_27_28']:.1f} | resid28 {r['resid_28']:.1f} | AUC28 {r['auc_28']:.3f} | {r['action']}"
P("\n== top 30 by model reliance"); [P(fmt(r)) for r in T.sort("gain_rank").head(30).iter_rows(named=True)]
P("\n== top 25 by train->test drift"); [P(fmt(r)) for r in T.sort("psi_train_test", descending=True).head(25).iter_rows(named=True)]
P("\n== most unstable relation among the 150 most-used features"); [P(fmt(r)) for r in T.filter(pl.col("gain_rank") <= 150).with_columns((pl.col("rel_26_27") + pl.col("rel_27_28")).alias("u")).sort("u", descending=True).head(20).iter_rows(named=True)]
P("\n== named features: daily distribution, relationship by bin and day (common hours), segments")
seen28 = post.filter(pl.Series(m28)).is_in(post.filter(pl.Series(d < D(28))).unique().implode()).to_numpy()
for c in ("feature267", "feature286", "feature265", "feature284", "feature54"):
    if c not in feats: P(c, "not in the model's feature list"); continue
    j = feats.index(c); P("\n" + fmt(T.filter(pl.col("feature") == c).row(0, named=True)))
    for nm, v in [("26 Oct", X[m26, j]), ("27 Oct", X[m27, j]), ("28 Oct", X[m28, j])] + [(f"test {str(x)[5:]}", Xt[td == x, j]) for x in np.unique(td)]:
        f = np.isfinite(v); P(f"   {nm:10s} mean {np.nanmean(v):12.4f} sd {np.nanstd(v):12.4f} q10/50/90 " + " / ".join(f"{q:.4f}" for q in np.quantile(v[f], [.1, .5, .9])) + f" missing {1 - f.mean():.3f}")
    dig, nb = bins(j); b = dig(X[:, j])
    for nm, m in (("26 Oct 00-17h", m26 & ch), ("27 Oct 00-17h", m27 & ch), ("28 Oct 00-17h", m28 & ch)): P(f"   watch rate by bin {nm}: " + " ".join(f"{(y[m][b[m] == k].mean() if (b[m] == k).sum() > 300 else float('nan')):.4f}" for k in range(nb)))
    v = X[m28, j]; f = np.isfinite(v)
    for nm, s in (("post seen", seen28), ("post unseen", ~seen28)): P(f"   28 Oct {nm}: univariate AUC {roc_auc_score(y[m28][f & s], v[f & s]):.4f}; 27 Oct all {roc_auc_score(y[m27][np.isfinite(X[m27, j])], X[m27, j][np.isfinite(X[m27, j])]):.4f}; 26 Oct all {roc_auc_score(y[m26][np.isfinite(X[m26, j])], X[m26, j][np.isfinite(X[m26, j])]):.4f}")
P("\nDONE")
