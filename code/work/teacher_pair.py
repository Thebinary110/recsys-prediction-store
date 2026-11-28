"""GATE A of AUC-aligned distillation: same forward-chained, user-grouped protocol as teacher_fc.py, but the teacher is trained with a GLOBAL
pairwise ranking objective (rank:pairwise, ONE query group = all rows, so sampled (pos, neg) pairs cross requests and users).
Only target day 27 Oct (gate test); compared with the BCE teacher (0.89145). Output work/cache/teacher_pair_27.npy.
Original header follows. Forward-chained privileged teacher (replaces the leaky teacher_oof.py).
Teacher = xgb3-config XGBoost on x9xr (cross-row, label-free features + x2). Target for a train row on day D in user group k
(raw feature5 hashed into 4 groups) = teacher fitted on rows with date < D plus rows of day D from the other 3 groups.
So no row's target comes from a model that saw its own label, its own user on that day, or any later day.
Targets are produced for days 25, 26, 27 Oct (28 Oct is never a target and never used: both folds' validation days are >= 27).
Output: work/cache/teacher_fc.npy (length = train rows, NaN on 28 Oct)."""
import polars as pl, numpy as np, xgboost as xgb, gc, datetime as dt
from sklearn.metrics import roc_auc_score
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
def log(*a):
    s = dt.datetime.now().strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open("runs/teacher_pair.log", "a").write(s + "\n")
T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x9xr.feather")], how="horizontal")
drop = {"watched", "date", "request_id", "id", "wday", "feature5", "feature18", "feature24", "feature23"}; feats = [c for c in T.columns if c not in drop]
y = T["watched"].to_numpy(); d = T["date"].to_numpy(); X = T.select(feats).to_numpy().astype(np.float32); del T; gc.collect()
g = (pl.read_parquet("data/train.parquet", columns=["feature5"])["feature5"].hash(seed=11) % 4).to_numpy()
P = dict(objective="rank:pairwise", lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=int(__import__("os").environ.get("NPAIR", 4)), eval_metric="auc", tree_method="hist", device="cuda", learning_rate=0.03, max_depth=8, min_child_weight=50, subsample=0.8, colsample_bytree=0.3, reg_lambda=20, max_bin=256, seed=0)
tgt = np.full(len(y), np.nan, np.float32); log(f"teacher features {len(feats)}")
for D in ("2026-10-27",):
    D = np.datetime64(D)
    for k in range(4):
        fit = (d < D) | ((d == D) & (g != k)); idx = np.where((d == D) & (g == k))[0]
        m = xgb.train(P, xgb.QuantileDMatrix(X[fit], y[fit], qid=np.zeros(int(fit.sum()), np.int64), feature_names=feats), 900); gc.collect()
        tgt[idx] = np.concatenate([m.inplace_predict(X[idx[i:i + 200000]]) for i in range(0, len(idx), 200000)]); del m; gc.collect()
        log(f"target day {D} group {k}: fit rows {fit.sum()}, scored {len(idx)}, AUC {roc_auc_score(y[idx], tgt[idx]):.5f}")
    m_ = d == D; log(f"day {D}: teacher target AUC {roc_auc_score(y[m_], tgt[m_]):.5f}, mean {tgt[m_].mean():.4f} vs label rate {y[m_].mean():.4f}")
    np.save("work/cache/teacher_pair_27.npy", tgt)
    b = np.load("work/cache/teacher_fc.npy"); from scipy.stats import rankdata
    for a in (.25, .5): log(f"rank mix BCE teacher + {a} pairwise teacher: AUC {roc_auc_score(y[m_], (1 - a) * rankdata(b[m_]) + a * rankdata(tgt[m_])):.5f} (BCE alone {roc_auc_score(y[m_], b[m_]):.5f})")
log("done")
