"""ELIGIBLE TRACK: AutoGluon-Tabular 1.4 (separate venv ~/venvs/ag) on the novec row features (inputs from work/ag_prep.py).
Memory-bounded model set (LightGBM, LightGBM extra-trees, CatBoost, XGBoost, ExtraTrees 100 trees / 30k leaves), 5-fold request-grouped bagging
(sequential folds) + 1 stack level; neural models excluded (CPU torch). Hard labels. Run inside loop/capped.sh.
Usage: ag_fold.py <fold 27|28|g> [time_limit_s]. Writes runs/L_ag_s0_<fold>/val_pred.npy."""
import sys, os, time, gc, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from autogluon.tabular import TabularPredictor
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
fold = sys.argv[1]; TL = int(sys.argv[2]) if len(sys.argv) > 2 else 7200
out = f"runs/L_ag_s0_{fold}"; os.makedirs(out, exist_ok=True)
def log(*a):
    s = time.strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True); open(f"{out}/log.txt", "a").write(s + "\n")
Xtr = pl.read_ipc(f"work/cache/ag_{fold}_tr.feather").to_pandas(); log(f"fold {fold}: train {Xtr.shape}, time limit {TL}s")
HP = {"GBM": [{}, {"extra_trees": True, "ag_args": {"name_suffix": "XT"}}], "CAT": [{}], "XGB": [{}],
      "XT": [{"n_estimators": 100, "max_leaf_nodes": 30000, "criterion": "entropy", "ag_args": {"name_suffix": "Small"}}]}
pr = TabularPredictor(label="__y", eval_metric="roc_auc", problem_type="binary", groups="__g", path=f"$HOME/venvs/ag_models/{fold}", verbosity=2)
pr.fit(Xtr, presets="best_quality", hyperparameters=HP, time_limit=TL, num_bag_folds=5, num_stack_levels=1, dynamic_stacking=False,
       ag_args_fit={"num_gpus": 0, "ag.max_memory_usage_ratio": float(os.environ.get("AGRATIO", "1.0"))}, ag_args_ensemble={"fold_fitting_strategy": "sequential_local"}, num_cpus=16, memory_limit=int(os.environ.get("AGMEM", "40")))
del Xtr; gc.collect()
V = pl.read_ipc(f"work/cache/ag_{fold}_va.feather")
if fold.endswith("full"):                                                     # test predictions
    ids = V["id"]; p = np.concatenate([pr.predict_proba(V[i:i + 100000].drop("id").to_pandas(), as_pandas=False)[:, 1] for i in range(0, len(V), 100000)])
    np.save(f"{out}/test_pred.npy", p.astype(np.float32)); pl.DataFrame({"id": ids, "watched": p}).write_csv(f"subs/T_ag_{fold}.csv"); log(f"wrote subs/T_ag_{fold}.csv mean {p.mean():.4f}")
    log("\n" + pr.leaderboard(silent=True)[["model", "score_val", "fit_time"]].head(12).to_string()); sys.exit(0)
y = V["__y"].to_numpy()
p = np.concatenate([pr.predict_proba(V[i:i + 100000].drop("__y").to_pandas(), as_pandas=False)[:, 1] for i in range(0, len(V), 100000)])
np.save(f"{out}/val_pred.npy", p.astype(np.float32)); log(f"VAL AUC {roc_auc_score(y, p):.5f}")
log("\n" + pr.leaderboard(silent=True)[["model", "score_val", "fit_time"]].head(12).to_string())
