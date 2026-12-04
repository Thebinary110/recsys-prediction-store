"""CPU cost of the AutoGluon stack member (run with the AutoGluon environment, after report/bench.py):
    ~/venvs/ag/bin/python report/bench_ag.py
Adds the entry "AutoGluon stack" to report/data/bench.json. Cost is process CPU time (all threads summed), because the
stack runs several libraries with their own thread pools."""
import json, os, time, numpy as np, polars as pl
from autogluon.tabular import TabularPredictor

pr = TabularPredictor.load(os.path.expanduser("~/venvs/ag_models/full"), require_py_version_match=False)
V = pl.read_ipc("work/cache/ag_full_va.feather", n_rows=500).drop("id").to_pandas()
pr.persist()                                                                  # models in memory, as a server would hold them
lb = pr.leaderboard(silent=True); best = pr.model_best
def cost(b, reps):
    pr.predict_proba(V[:b], as_pandas=False); c, w = [], []
    for _ in range(reps):
        a, a2 = time.process_time(), time.perf_counter(); pr.predict_proba(V[:b], as_pandas=False); c.append(time.process_time() - a); w.append(time.perf_counter() - a2)
    return float(np.median(c) * 1e3), float(np.median(w) * 1e3)
res = {b: cost(b, r) for b, r in ((1, 5), (50, 5), (500, 3))}
size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(os.path.expanduser("~/venvs/ag_models/full")) for f in fs) / 1e9
p = "report/data/bench.json"; out = json.load(open(p))
out["latency"]["AutoGluon stack"] = {"models": int(len(lb)), "best": best, "disk_gb": size, "features": int(V.shape[1]),
                                     "cpu_ms": {str(b): v[0] for b, v in res.items()}, "wall_ms": {str(b): v[1] for b, v in res.items()}}
json.dump(out, open(p, "w"), indent=1); print(out["latency"]["AutoGluon stack"])
