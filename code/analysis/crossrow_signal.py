"""Which small cross-row signal is worth ~+0.001 AUC on top of the row-only model, and why (local analysis, no submission).
Row-only reference = novec xgb 3-seed bag (runs/L_novec_s*_{27,28}). Every adjustment is FITTED on 27 Oct predictions and SCORED on 28 Oct."""
import polars as pl, numpy as np, json, xgboost as xgb, sys
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from scipy.stats import spearmanr
out = open("analysis/crossrow_signal.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()
T = pl.read_ipc("work/cache/train.feather", columns=["watched", "date", "request_id"]); y = T["watched"].to_numpy(); d = T["date"].to_numpy()
v27, v28 = d == np.datetime64("2026-10-27"), d == np.datetime64("2026-10-28")
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
z27 = lg(np.mean([np.load(f"runs/L_novec_s{k}_27/val_pred.npy") for k in range(3)], 0)); z28 = lg(np.mean([np.load(f"runs/L_novec_s{k}_28/val_pred.npy") for k in range(3)], 0))
y27, y28 = y[v27], y[v28]; base = roc_auc_score(y28, z28); P(f"row-only reference AUC 28 Oct {base:.5f} (27 Oct {roc_auc_score(y27, z27):.5f})")
sch = list(pl.read_ipc_schema("work/cache/train_x10xr.feather")); xr = [c for c in sch if c.startswith("xr_")]; P(f"cross-row columns available: {len(xr)}")
def gain(f27, f28):                                          # 2-input stacker [row-only logit, feature], fit on 27, scored on 28
    m = HGB(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=500, random_state=0).fit(np.c_[z27, f27], y27)
    return roc_auc_score(y28, m.predict_proba(np.c_[z28, f28])[:, 1]) - base
ctrl = gain(np.zeros(len(z27)), np.zeros(len(z28))); P(f"control (stacker with a constant feature): {ctrl:+.5f}  <- subtract from the gains below")
# --- A. every cross-row column alone
P("\n== A. gain of ONE cross-row column on top of the row-only model (fit 27 -> score 28), best 40")
res = []
for i in range(0, len(xr), 60):
    X = pl.read_ipc("work/cache/train_x10xr.feather", columns=xr[i:i + 60]).to_numpy().astype(np.float32)
    for j, c in enumerate(xr[i:i + 60]):
        f27, f28 = X[v27, j], X[v28, j]; ok = np.isfinite(f28)
        res.append((gain(f27, f28) - ctrl, c, roc_auc_score(y28[ok], f28[ok]) if ok.sum() > 1000 and np.nanstd(f28) > 0 else np.nan, np.isfinite(f28).mean(), len(np.unique(f28[ok][:200000]))))
res.sort(reverse=True); json.dump([(float(g), c) for g, c, *_ in res], open("analysis/crossrow_gain.json", "w"))
for g, c, a, cov, nu in res[:40]: P(f"{g:+.5f}  {c:34s} alone-AUC {a:.4f} coverage {cov:.2f} distinct {nu}")
P("... weakest 5:"); [P(f"{g:+.5f}  {c}") for g, c, *_ in res[-5:]]
P("columns with gain in [+0.0005, +0.0030] (the size of the gap to 0.83609):"); [P(f"  {g:+.5f} {c}") for g, c, *_ in res if 0.0005 <= g <= 0.003]
# --- B. request size: information ladder
q = pl.read_ipc("work/cache/train_x10xr.feather", columns=["xr_req_n"])["xr_req_n"].to_numpy(); q27, q28 = q[v27], q[v28]
P("\n== B. request size (rows in the request): how many bits are needed")
P(f"full feature gain {gain(q27, q28) - ctrl:+.5f}; request size alone AUC {roc_auc_score(y28, -q28):.4f}")
H = lambda p: 0 if p in (0, 1) else -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
for t in (2, 3, 5, 8, 12, 16, 18, 20, 22): P(f"  1-bit flag size>={t:2d}: share {np.mean(q28 >= t):.4f} entropy {H(np.mean(q28 >= t)):.3f} bits  gain {gain((q27 >= t) * 1.0, (q28 >= t) * 1.0) - ctrl:+.5f}")
P("  watch rate by request size (28 Oct): " + " ".join(f"{int(s)}:{y28[q28 == s].mean():.3f}" for s in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 24) if (q28 == s).sum() > 200))
rq = T["request_id"].filter(pl.Series(v28)); g = pl.DataFrame({"r": rq, "y": y28, "z": z28}).group_by("r").agg(pl.len().alias("n"), pl.col("y").sum().alias("s"), pl.col("z").mean().alias("zm"))
P(f"  watches per request: mean {g['s'].mean():.3f}; by size " + " ".join(f"{k}:{g.filter(pl.col('n') == k)['s'].mean():.3f}" for k in (1, 2, 5, 10, 20)))
# --- C. within- vs between-request decomposition of the row-only model
P("\n== C. where the row-only model loses: within-request vs between-request ranking (28 Oct)")
j = pl.DataFrame({"r": rq, "y": y28, "z": z28}).join(g, on="r")
zc = (j["z"] - j["zm"]).to_numpy(); zm = j["zm"].to_numpy(); yy = j["y"].to_numpy(); nn = j["n"].to_numpy()
P(f"  AUC row-only {roc_auc_score(yy, j['z'].to_numpy()):.4f} | request-mean score only {roc_auc_score(yy, zm):.4f} | within-request deviation only {roc_auc_score(yy, zc):.4f}")
P(f"  oracle: add the true request effect (-log size) to the row score: {roc_auc_score(yy, j['z'].to_numpy() - np.log(nn)):.4f}; deviation - log size: {roc_auc_score(yy, zc - np.log(nn)):.4f}")
P(f"  spearman(row-only score, request size) {spearmanr(j['z'].to_numpy()[:300000], nn[:300000])[0]:.3f}")
# --- D. can a row see its request size? (row-only features -> request size)
P("\n== D. is request size visible from the row alone? xgb regression row-only features -> request size (train days < 28, test 28 Oct)")
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"} | set(open("loop/novec_drop.txt").read().strip().split(","))
F = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x2.feather")], how="horizontal"); feats = [c for c in F.columns if c not in drop]
X = F.select(feats).to_numpy().astype(np.float32); del F; tr = d < np.datetime64("2026-10-28")
m = xgb.train(dict(objective="reg:squarederror", tree_method="hist", device="cuda", learning_rate=0.05, max_depth=8, min_child_weight=100, subsample=0.8, colsample_bytree=0.4, max_bin=256), xgb.QuantileDMatrix(X[tr], q[tr], max_bin=256), 500)
ph = m.inplace_predict(X[v28]); r2 = 1 - ((q28 - ph) ** 2).sum() / ((q28 - q28.mean()) ** 2).sum()
P(f"  R2 {r2:.3f}, spearman {spearmanr(ph[:300000], q28[:300000])[0]:.3f}; AUC of flag size>=20 from row features {roc_auc_score(q28 >= 20, ph):.4f}")
P(f"  gain from the row-only ESTIMATE of request size (legit, row-only): {gain(m.inplace_predict(X[v27]), ph) - ctrl:+.5f}   [note: estimator trained on days < 28 incl. 27 -> optimistic for the 27 fit side]")
imp = m.get_score(importance_type="total_gain"); top = sorted(imp.items(), key=lambda kv: -kv[1])[:12]; P("  row features that reveal request size most: " + ", ".join(f"{feats[int(k[1:])]}" for k, _ in top))
P("\nDONE")
