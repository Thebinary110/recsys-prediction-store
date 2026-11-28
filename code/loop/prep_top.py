"""top300: tune15 config fit on 25-26 Oct only (600 rounds, no evaluation set), keep the 300 highest-gain features.
Writes loop/top300_drop.txt = DROP list (base drops + every other feature). Fold-safe for 27 / 28 / gap folds."""
import polars as pl, numpy as np, xgboost as xgb, datetime as dt
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
T = pl.concat([pl.read_ipc("work/cache/train.feather"), pl.read_ipc("work/cache/train_x2.feather")], how="horizontal")
T = T.filter(pl.col("date") <= dt.date(2026, 10, 26)); base = ["feature5", "feature18", "feature24", "feature23"]
feats = [c for c in T.columns if c not in {"watched", "date", "request_id", "id", "wday", *base}]
P = dict(objective="binary:logistic", tree_method="hist", device="cuda", learning_rate=0.03, max_depth=8, min_child_weight=200, subsample=0.9, colsample_bytree=0.4, reg_lambda=20, reg_alpha=2, max_bin=256, seed=0)
m = xgb.train(P, xgb.QuantileDMatrix(T.select(feats).to_numpy().astype(np.float32), T["watched"].to_numpy(), feature_names=feats, max_bin=256), 600)
g = m.get_score(importance_type="total_gain"); keep = sorted(g, key=g.get, reverse=True)[:300]
open("loop/top300_drop.txt", "w").write(",".join(base + [c for c in feats if c not in keep]))
fam = lambda c: c.split("_")[0] if not c.startswith("feature") or "_" not in c else "vec"
import collections; print("features used", len(g), "of", len(feats), "| kept by family", collections.Counter(fam(c) for c in keep))
