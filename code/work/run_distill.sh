#!/bin/bash
# forward-chained distillation students: xgb3 config, SOFT a in {.25,.5,.75}, both folds
until grep -q -e "done" -e Traceback runs/teacher_fc.log runs_teacher_fc.stdout 2>/dev/null; do sleep 60; done
grep -q Traceback runs_teacher_fc.stdout && exit 1
.venv/bin/python -I - <<'P'
import numpy as np, polars as pl
t = np.load("work/cache/teacher_fc.npy"); d = pl.read_ipc("work/cache/train.feather", columns=["date"])["date"].to_numpy()
for D in ("2026-10-27", "2026-10-28"):
    v = np.datetime64(D); keep = d <= v; a = t[keep].copy(); tr = d[keep] < v
    assert np.isfinite(a[tr]).all(); a[~tr] = 0.0          # validation-day rows never train; placeholder only
    np.save(f"work/cache/teacher_fc_{D[-2:]}.npy", a.astype(np.float32)); print(D, "train rows with targets", tr.sum())
P
for D in 27 28; do for A in 0.25 0.5 0.75; do
  env X2=x2 DROP=feature5,feature18,feature24,feature23 VALDAY=2026-10-$D SOFT=$A TEACHER=work/cache/teacher_fc_$D.npy .venv/bin/python work/train_xgb.py fc_s${A}_$D
done; done
echo DISTILLDONE
