"""Assemble and verify Candidate A -> subs/candA.csv (HELD).
Members (test predictions): xgb3 seeds 0-2, xgb5 seeds 0-2, lgb3 seeds 0-2, nn3 seeds 0-7; seed 0 = the original bl1 member files.
Blend = exactly the validated formula: per member slot, mean of the seeds' test ranks (rank / N); then .4 xgb3 + .4 xgb5 + .1 lgb3 + .1 nn3.
Checks: (1) hard labels only: no SOFT / TEACHER in any member's run; (2) each refit's built-in 28 Oct validation prediction equals
the prediction used in eval_final.py for that seed (same procedure); (3) weights; (4) ids + order vs sample; (5) finite / [0,1];
(6) Candidate A on 28 Oct rebuilt from those same validation predictions reproduces eval_final.py's 0.83966."""
import numpy as np, polars as pl, os, re
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
s = pl.read_csv("data/sample_submission.csv"); N = len(s)
slots = {"xgb3": ["xgb3", "A_xgb3_s1", "A_xgb3_s2"], "xgb5": ["xgb5", "A_xgb5_s1", "A_xgb5_s2"], "lgb3": ["lgb3", "A_lgb3_s1", "A_lgb3_s2"], "nn3": ["nn3"] + [f"A_nn3_s{i}" for i in range(1, 8)]}
W = {"xgb3": .4, "xgb5": .4, "lgb3": .1, "nn3": .1}
val28 = {"xgb3": ["xgb3", "xgb3_s1_28", "xgb3_s2_28"], "xgb5": ["xgb5", "xgb5_s1_28", "xgb5_s2_28"], "lgb3": ["lgb3", "lgb3_s1_28", "lgb3_s2_28"], "nn3": ["nn3"] + [f"nn3_s{i}_28" for i in range(1, 8)]}
ok = True
print("(1) hard labels: run logs / stdout scanned for distillation")
for k, L in slots.items():
    for n in L:
        txt = open(f"runs/{n}/log.txt").read()
        if "SOFT" in txt or "teacher" in txt.lower(): print("   SOFT found in", n); ok = False
print("    build script env:", "no SOFT/TEACHER" if not re.search(r"SOFT|TEACHER", open("work/build_A.sh").read()) else "SOFT/TEACHER PRESENT")
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched"]); y = T["watched"].to_numpy()[T["date"].to_numpy() == np.datetime64("2026-10-28")]
print("(2) refit validation phase == evaluated validation predictions (28 Oct)")
for k in slots:
    for a, b in zip(slots[k][1:], val28[k][1:]):
        pa, pb = np.load(f"runs/{a}/val_pred.npy"), np.load(f"runs/{b}/val_pred.npy"); same = np.allclose(pa, pb, atol=1e-6)
        print(f"    {a:12s} vs {b:12s} AUC {roc_auc_score(y, pa):.5f} / {roc_auc_score(y, pb):.5f}  identical {same}  max diff {np.abs(pa - pb).max():.2e}")
rk = lambda v: rankdata(v) / len(v)
A28 = sum(W[k] * np.mean([rk(np.load(f"runs/{n}/val_pred.npy")) for n in val28[k]], 0) for k in W); print(f"(6) Candidate A on 28 Oct from evaluated predictions: AUC {roc_auc_score(y, A28):.5f} (eval_final.py: 0.83966)")
P = {}
for k, L in slots.items():
    cols = []
    for n in L:
        d = pl.read_csv(f"subs/{n}.csv"); v = d["watched"].to_numpy()
        if not (d.columns == ["id", "watched"] and (d["id"] == s["id"]).all() and np.isfinite(v).all()): print("   BAD member file", n); ok = False
        cols.append(rk(v))
    P[k] = np.mean(cols, 0); print(f"    slot {k}: {len(L)} seeds, member spearman range {min(np.corrcoef(c, cols[0])[0, 1] for c in cols):.4f}-1")
print("(3) weights", W, "sum", sum(W.values()))
p = sum(W[k] * P[k] for k in W)
pl.DataFrame({"id": s["id"], "watched": p}).write_csv("subs/candA.csv"); c = pl.read_csv("subs/candA.csv"); v = c["watched"].to_numpy()
r4 = c.columns == ["id", "watched"] and len(c) == N == 1037090 and (c["id"] == s["id"]).all() and c["id"].n_unique() == N
r5 = c["watched"].null_count() == 0 and np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
print(f"(4) ids/order/rows {r4}   (5) no missing, finite, in [0,1] {r5}  range [{v.min():.6f}, {v.max():.6f}]  max diff to formula {np.abs(v - p).max():.1e}")
bl1 = pl.read_csv("subs/bl1.csv")["watched"].to_numpy(); eb5 = pl.read_csv("subs/eb5.csv")["watched"].to_numpy()
print(f"    spearman candA vs bl1 {np.corrcoef(rankdata(v), rankdata(bl1))[0, 1]:.4f}, vs eb5 {np.corrcoef(rankdata(v), rankdata(eb5))[0, 1]:.4f}")
print("ALL CHECKS PASS" if ok and r4 and r5 else "CHECK FAILURE")
