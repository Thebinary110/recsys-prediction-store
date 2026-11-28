"""Controlled learning-curve experiment (USER plan, 2026-11-22). ONE model family (novec xgb, tune15 params), ONE validation set (28 Oct, lockbox
rows excluded). Only two things vary: (1) training volume = random subsample of whole requests from 25-27 Oct at 1/16 .. 1/1; (2) which feature
family is present. Early stopping on a 10 % request holdout taken from the TRAINING sample (never the validation day).
Part B holds volume fixed and varies only recency: random sample of 25-27 vs 25-26 only vs 27 only.
Writes analysis/learning_curve.txt + .json."""
import polars as pl, numpy as np, xgboost as xgb, json, datetime as dt
from sklearn.metrics import roc_auc_score
out = open("analysis/learning_curve.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(dt.datetime.now().strftime("%T"), s, flush=True); out.write(s + "\n"); out.flush()
A = pl.read_ipc("work/cache/train.feather"); B = pl.read_ipc("work/cache/train_x2pe28.feather"); d = A["date"].to_numpy(); y = A["watched"].to_numpy().astype(np.float32)
ids = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"}; vec = set(open("loop/novec_drop.txt").read().strip().split(","))
cols = [c for c in A.columns if c not in ids] + list(B.columns); X = pl.concat([A.select([c for c in A.columns if c not in ids]), B], how="horizontal").to_numpy().astype(np.float32)
rq = A["request_id"].cast(pl.Categorical).to_physical().to_numpy(); del A, B
fam = lambda c: "rawvec" if c in vec else "pe" if c.startswith("pe_") else "te" if c.startswith(("te_", "ten_")) else "sim" if c[:4] in ("dot_", "cos_", "nrm_") else "raw"
F = np.array([fam(c) for c in cols]); P("columns per family:", {k: int((F == k).sum()) for k in ("raw", "sim", "te", "rawvec", "pe")})
VAR = {"base (raw+sim+te)": ("raw", "sim", "te"), "raw only": ("raw",), "raw+sim (no te)": ("raw", "sim"), "raw+te (no sim)": ("raw", "te"), "base + raw vectors": ("raw", "sim", "te", "rawvec"), "base + row estimates of cross-row signals": ("raw", "sim", "te", "pe")}
lb = np.zeros(len(d), bool); lb[d == np.datetime64("2026-10-28")] = np.load("loop/lockbox_28.npy"); va = (d == np.datetime64("2026-10-28")) & ~lb; pool = d < np.datetime64("2026-10-28")
PM = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", device="cuda", learning_rate=0.05, max_depth=8, min_child_weight=200.0, subsample=0.9, colsample_bytree=0.4, reg_lambda=20.0, reg_alpha=2.0, max_bin=256, seed=0)
def run(mask, fams, seed):
    j = np.where(np.isin(F, fams))[0]; u = np.random.default_rng(1000 + seed).random(rq.max() + 1)[rq]; fit, es = mask & (u >= 0.1), mask & (u < 0.1)
    dtr = xgb.QuantileDMatrix(X[fit][:, j], y[fit], max_bin=256); des = xgb.QuantileDMatrix(X[es][:, j], y[es], ref=dtr)
    m = xgb.train(PM, dtr, 4000, evals=[(des, "es")], early_stopping_rounds=100, verbose_eval=False)
    return roc_auc_score(y[va], m.predict(xgb.DMatrix(X[va][:, j]), iteration_range=(0, m.best_iteration + 1))), int(fit.sum()), m.best_iteration
res = {}
P("\n== A. volume x feature family (validation 28 Oct; AUC, mean over subsample seeds)")
for frac in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0):
    for v, fams in VAR.items():
        r = []
        for s in range(2 if frac < 0.5 else 1):
            u = np.random.default_rng(s).random(rq.max() + 1)[rq]; a, n, it = run(pool & (u < frac), fams, s); r.append(a)
        res[f"{frac}|{v}"] = r; P(f"frac {frac:.4f} rows {n:8d} | {v:44s} AUC {np.mean(r):.5f}" + (f" (seeds {r[0]:.5f} / {r[1]:.5f})" if len(r) > 1 else "") + f" rounds {it}")
    json.dump(res, open("analysis/learning_curve.json", "w"))
P("\n   marginal value of each family vs volume (AUC difference):")
for frac in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0):
    g = lambda v: np.mean(res[f"{frac}|{v}"])
    P(f"   frac {frac:.4f}: similarities {g('base (raw+sim+te)') - g('raw+te (no sim)'):+.5f} | learned rates {g('base (raw+sim+te)') - g('raw+sim (no te)'):+.5f} | raw vectors {g('base + raw vectors') - g('base (raw+sim+te)'):+.5f} | row estimates {g('base + row estimates of cross-row signals') - g('base (raw+sim+te)'):+.5f} | sim+te together {g('base (raw+sim+te)') - g('raw only'):+.5f}")
P("\n== B. recency at fixed volume (base features)")
u = np.random.default_rng(7).random(rq.max() + 1)[rq]; n27 = (d == np.datetime64("2026-10-27")).sum()
for nm, m in (("random sample of 25-27 Oct", pool & (u < n27 / pool.sum())), ("25-26 Oct only (older)", d < np.datetime64("2026-10-27")), ("27 Oct only (newest)", d == np.datetime64("2026-10-27"))):
    for v in ("base (raw+sim+te)", "raw only"):
        a, n, it = run(m, VAR[v], 0); res[f"B|{nm}|{v}"] = [a]; P(f"{nm:28s} rows {n:8d} | {v:20s} AUC {a:.5f} rounds {it}")
json.dump(res, open("analysis/learning_curve.json", "w")); P("\nDONE")
