"""Which cross-row features drive xr8 (x10xr, xgb3 params, train 25-27 -> val 28)? total_gain + mean |SHAP| on 60k val rows, grouped by family."""
import polars as pl, numpy as np, xgboost as xgb, json, re, collections
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x10xr.feather")], how="horizontal")
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"}
feats = [c for c in T.columns if c not in drop]; base = set(pl.read_ipc_schema("work/cache/train.feather"))
va = (T["date"] == T["date"].max()).to_numpy(); y = T["watched"].to_numpy(); X = T.select(feats).to_numpy().astype(np.float32); del T
P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", learning_rate=0.03, max_depth=8, min_child_weight=50, subsample=0.8, colsample_bytree=0.3, reg_lambda=20, max_bin=256, seed=0)
dtr = xgb.QuantileDMatrix(X[~va], y[~va], feature_names=feats, max_bin=256); dva = xgb.QuantileDMatrix(X[va], y[va], ref=dtr, feature_names=feats, max_bin=256)
m = xgb.train(P, dtr, 5000, evals=[(dva, "val")], early_stopping_rounds=200, verbose_eval=500)
print("VAL AUC", roc_auc_score(y[va], m.predict(dva, iteration_range=(0, m.best_iteration + 1))), "iter", m.best_iteration, flush=True)
g = m.get_score(importance_type="total_gain")
rng = np.random.default_rng(0); iv = np.where(va)[0]; s = rng.choice(iv, 60000, replace=False)
m.set_param({"device": "cuda"}); sh = m.predict(xgb.DMatrix(X[s], feature_names=feats), pred_contribs=True, iteration_range=(0, m.best_iteration + 1))[:, :-1]
ms = np.abs(sh).mean(0)
def fam(c):
    if c in base and not c.startswith(("cos_", "dot_", "nrm_", "te_", "ten_")): return "row: raw column"
    if c.startswith(("cos_", "dot_", "nrm_")): return "row: vector cos/dot/norm"
    if c.startswith(("te_", "ten_")): return "row: id history (te/ten)"
    if c in ("xr_req_n", "xr_req_nposts"): return "XR request size"
    if c.startswith(("xr_usr_n", "xr_usr_nreq", "xr_usr_nposts", "xr_usr_ncreators")): return "XR user activity counts"
    if c.startswith(("xr_usr_dt", "xs_usr_dt", "xr_usr_pos", "xr_usr_span", "xr_usr_relpos")): return "XR user timing (prev/next request gaps)"
    if c.startswith(("xr_req_dt", "xr_req_pos", "xr_req_span", "xr_req_relpos")): return "XR request timing"
    if c.startswith(("xr_rk_", "xr_rm_")): return "XR within-request rank/mean of affinity"
    if c.startswith(("xr_um_", "xr_us_")): return "XR within-user mean/sd of affinity"
    if c.startswith(("xr_usr_post", "xr_usr_creator")): return "XR user x post/creator repeats"
    if c.startswith(("xr_post", "xr_creator", "xr_f20", "xr_f12")): return "XR item popularity in period"
    if c.startswith(("xq_", "xs_same", "xp_", "xc_")): return "XR post/creator next-appearance deltas"
    return "XR other: " + re.sub(r"\d+", "#", c)[:20]
F = collections.defaultdict(lambda: [0.0, 0.0, 0]); tg = sum(g.values()); ts = ms.sum()
for j, c in enumerate(feats): f = F[fam(c)]; f[0] += g.get(c, 0) / tg; f[1] += ms[j] / ts; f[2] += 1
print("\nfamily | share of gain | share of |SHAP| | n cols")
for k, v in sorted(F.items(), key=lambda kv: -kv[1][1]): print(f"{k:45s} {v[0]:.3f} {v[1]:.3f} {v[2]}")
order = np.argsort(-ms); print("\ntop 40 features by mean |SHAP|:")
for j in order[:40]: print(f"  {feats[j]:32s} {ms[j] / ts:.4f}  {fam(feats[j])}")
json.dump({feats[j]: float(ms[j] / ts) for j in order[:300]}, open("analysis/xr_shap_top.json", "w"))
