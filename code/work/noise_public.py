"""How much can a public-leaderboard AUC move because of WHICH test rows are public?
On 28 Oct (492,941 rows ~ 48 % of the test size), draw random public splits of whole requests at fractions 20 / 30 / 50 %
(1,000 draws each) and record: sd of the AUC of one model (bl1-equivalent), sd of the AUC difference between two highly similar
models (bl1 vs Candidate A), and sd of the difference between two different-looking eligible models (bl1 vs single nn3).
Scale to the test file: public rows = fraction x 1,037,090; sd scales ~ 1/sqrt(rows)."""
import numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); va = T["date"].to_numpy() == np.datetime64("2026-10-28"); y = T["watched"].to_numpy()[va]
one = lambda n: rankdata(np.load(f"runs/{n}/val_pred.npy")) / len(y); bag = lambda L: np.mean([one(n) for n in L], 0)
bl1 = .4 * one("xgb3") + .4 * one("xgb5") + .1 * one("lgb3") + .1 * one("nn3")
A = .4 * bag(["xgb3", "xgb3_s1_28", "xgb3_s2_28"]) + .4 * bag(["xgb5", "xgb5_s1_28", "xgb5_s2_28"]) + .1 * bag(["lgb3", "lgb3_s1_28", "lgb3_s2_28"]) + .1 * bag(["nn3"] + [f"nn3_s{s}_28" for s in range(1, 8)])
nn = one("nn3"); rq = T["request_id"].filter(pl.Series(va)).cast(pl.Categorical).to_physical().to_numpy(); uq, inv = np.unique(rq, return_inverse=True)
rng = np.random.default_rng(0); print(f"full 28 Oct: bl1 {roc_auc_score(y, bl1):.5f}  A {roc_auc_score(y, A):.5f}  nn3 {roc_auc_score(y, nn):.5f}")
for frac in (.2, .3, .5):
    a, d1, d2 = [], [], []
    for _ in range(1000):
        m = rng.random(len(uq))[inv] < frac; a.append(roc_auc_score(y[m], bl1[m])); d1.append(roc_auc_score(y[m], A[m]) - roc_auc_score(y[m], bl1[m])); d2.append(roc_auc_score(y[m], bl1[m]) - roc_auc_score(y[m], nn[m]))
    k = np.sqrt(frac * len(y) / (frac * 1037090))       # rescale sd from this day's subset size to the same fraction of the test file
    print(f"public fraction {frac:.0%}: sd AUC one model {np.std(a) * k:.5f} | sd diff similar models (A - bl1) {np.std(d1) * k:.5f} (mean {np.mean(d1):+.5f}) | sd diff different models (bl1 - nn3) {np.std(d2) * k:.5f}")
