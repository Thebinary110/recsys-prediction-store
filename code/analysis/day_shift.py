"""What differs between the 27 Oct and 28 Oct folds (data and what the row-only model learns). Local analysis only."""
import polars as pl, numpy as np, xgboost as xgb, datetime as dt
from sklearn.metrics import roc_auc_score
out = open("analysis/day_shift.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()
R = pl.read_parquet("data/train.parquet", columns=["request_id", "feature1", "feature5", "feature18", "feature23", "watched"]).with_columns(pl.col("feature1").dt.date().alias("d"), pl.col("feature1").dt.hour().alias("h"))
days = sorted(R["d"].unique().to_list())
P("== 1. per day")
for x in days:
    D = R.filter(pl.col("d") == x); prev = R.filter(pl.col("d") < x)
    seen = lambda c: D[c].is_in(prev[c].unique().implode()).mean() if len(prev) else float("nan")
    rs = D.group_by("request_id").agg(pl.len().alias("n"), pl.col("watched").sum().alias("s"))
    P(f"{x}: rows {len(D):7d} requests {len(rs):6d} users {D['feature5'].n_unique():6d} hours {D['h'].min()}-{D['h'].max()} | watch rate {D['watched'].mean():.4f} | rows/request {rs['n'].mean():.2f} watches/request {rs['s'].mean():.3f} | rows with post seen on earlier days {seen('feature18'):.3f} creator {seen('feature23'):.3f} user {seen('feature5'):.3f}")
P("\n== 2. watch rate and row share by 6-hour block")
for x in days:
    D = R.filter(pl.col("d") == x).with_columns((pl.col("h") // 6).alias("b")).group_by("b").agg(pl.len().alias("n"), pl.col("watched").mean().alias("r")).sort("b")
    P(f"{x}: " + " | ".join(f"{b * 6:02d}-{b * 6 + 5:02d}h rows {n} rate {r:.4f}" for b, n, r in D.iter_rows()))
T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x2.feather")], how="horizontal"); d = T["date"].to_numpy(); y = T["watched"].to_numpy()
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"} | set(open("loop/novec_drop.txt").read().strip().split(","))
feats = [c for c in T.columns if c not in drop]; X = T.select(feats).to_numpy().astype(np.float32); del T
D_ = lambda s: np.datetime64(f"2026-10-{s}"); rng = np.random.default_rng(0)
grp = lambda c: "target rate (te_)" if c.startswith("te_") else "history count (ten_)" if c.startswith("ten_") else "vector dot/cos/norm" if c[:4] in ("dot_", "cos_", "nrm_") else "raw row feature"
P("\n== 3. feature drift between days (xgb told to separate the two days; 0.5 = identical)")
for a, b in (("26", "27"), ("27", "28")):
    for tag, cols in (("all row features", list(range(len(feats)))), ("without te_/ten_", [i for i, c in enumerate(feats) if not c.startswith(("te_", "ten_"))])):
        m = (d == D_(a)) | (d == D_(b)); idx = np.where(m)[0]; rng.shuffle(idx); cut = len(idx) // 2; lab = (d == D_(b)).astype(np.float32)
        bst = xgb.train(dict(objective="binary:logistic", tree_method="hist", device="cuda", max_depth=6, learning_rate=0.1, colsample_bytree=0.5), xgb.QuantileDMatrix(X[idx[:cut]][:, cols], lab[idx[:cut]]), 150)
        auc = roc_auc_score(lab[idx[cut:]], bst.inplace_predict(X[idx[cut:]][:, cols])); imp = bst.get_score(importance_type="total_gain"); top = sorted(imp.items(), key=lambda kv: -kv[1])[:8]
        P(f"{a} vs {b} [{tag}]: AUC {auc:.3f}; top drifting: " + ", ".join(feats[cols[int(k[1:])]] for k, _ in top))
P("\n== 4. what the row-only model learns in each fold (same xgb, 500 rounds)")
Pm = dict(objective="binary:logistic", tree_method="hist", device="cuda", learning_rate=0.05, max_depth=8, min_child_weight=200, subsample=0.9, colsample_bytree=0.4, reg_lambda=20, reg_alpha=2, max_bin=256)
raw = pl.read_parquet("data/train.parquet", columns=["feature18", "feature1"]); post = raw["feature18"]; hr = raw["feature1"].dt.hour().to_numpy(); imps = {}
for f in ("27", "28"):
    tr, va = d < D_(f), d == D_(f); bst = xgb.train(Pm, xgb.QuantileDMatrix(X[tr], y[tr], max_bin=256), 500); p = bst.inplace_predict(X[va]); imp = bst.get_score(importance_type="total_gain"); tot = sum(imp.values())
    g = {}; [g.__setitem__(grp(feats[int(k[1:])]), g.get(grp(feats[int(k[1:])]), 0) + v / tot) for k, v in imp.items()]; imps[f] = {feats[int(k[1:])]: v / tot for k, v in imp.items()}
    P(f"fold {f}: train rows {tr.sum()} val AUC {roc_auc_score(y[va], p):.5f} | gain share: " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(g.items(), key=lambda kv: -kv[1])))
    P("   top 10: " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(imps[f].items(), key=lambda kv: -kv[1])[:10]))
    sp = post.filter(pl.Series(va)).is_in(post.filter(pl.Series(tr)).unique().implode()).to_numpy(); yv = y[va]; hv = hr[va]
    P(f"   val AUC post seen in training ({sp.mean():.3f} of rows) {roc_auc_score(yv[sp], p[sp]):.4f} | post unseen {roc_auc_score(yv[~sp], p[~sp]):.4f} | " + " ".join(f"{b * 6:02d}-{b * 6 + 5:02d}h {roc_auc_score(yv[hv // 6 == b], p[hv // 6 == b]):.4f}" for b in range(4) if (hv // 6 == b).sum() > 5000 and yv[hv // 6 == b].sum() > 50))
    for c in ("te_feature18", "ten_feature18", "te_feature23"):
        j = feats.index(c); P(f"   {c}: train mean {np.nanmean(X[tr, j]):.4f} missing {np.isnan(X[tr, j]).mean():.3f} | val mean {np.nanmean(X[va, j]):.4f} missing {np.isnan(X[va, j]).mean():.3f}")
ch = sorted(((imps["28"].get(k, 0) - imps["27"].get(k, 0), k) for k in set(imps["27"]) | set(imps["28"])))
P("largest gain-share shifts 27 -> 28: down " + ", ".join(f"{k} {v:+.3f}" for v, k in ch[:6]) + " | up " + ", ".join(f"{k} {v:+.3f}" for v, k in ch[-6:]))
P("\nDONE")
