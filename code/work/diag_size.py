"""Can a row predict its own request's size from its OWN features? Size model (xgb regression on log size) trained on 25-26 Oct rows (row features only,
nn_x2 matrix, no ids), scored on 27 and 28. Then: does adding the predicted size to the watch model's logit help? (combo fit on 27, applied to 28)."""
import numpy as np, polars as pl, xgboost as xgb
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.linear_model import LogisticRegression
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); y = T["watched"].to_numpy()
ls = np.log(T.select(pl.len().over("request_id"))["len"].to_numpy().astype(float)); Xn = np.load("work/cache/nn_x2.npz")["Xn"]
tr = d < np.datetime64("2026-10-27"); d27, d28 = d == np.datetime64("2026-10-27"), d == np.datetime64("2026-10-28")
m = xgb.XGBRegressor(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, tree_method="hist", device="cuda", max_bin=256)
m.fit(Xn[tr], ls[tr]); s27, s28 = m.predict(Xn[d27]), m.predict(Xn[d28])
print(f"log request size predicted from the row alone: R2 27 Oct {r2_score(ls[d27], s27):.3f}, 28 Oct {r2_score(ls[d28], s28):.3f}; corr {np.corrcoef(ls[d28], s28)[0, 1]:.3f}")
print(f"AUC of -predicted size alone on 28: {roc_auc_score(y[d28], -s28):.4f} (true size 0.7552)")
imp = m.get_booster().get_score(importance_type="gain"); top = sorted(imp.items(), key=lambda t: -t[1])[:12]; print("top size predictors (Xn column idx: gain):", [(k, round(v, 1)) for k, v in top])
L = lambda k: np.mean([np.load(f"runs/{n}/val_pred.npy") for n in k], 0); lg = lambda p: np.log(p / (1 - p))
p27, p28 = L(["tune15_27", "tune15_s1_27", "tune15_s2_27"]), L(["tune15_28", "tune15_s1_28", "tune15_s2_28"])
c = LogisticRegression(C=10).fit(np.c_[lg(p27), s27], y[d27]); print("combo coef (logit, pred log size):", c.coef_.round(3))
q28 = c.decision_function(np.c_[lg(p28), s28]); print(f"28 Oct AUC: tune15 bag {roc_auc_score(y[d28], p28):.5f} -> + predicted size {roc_auc_score(y[d28], q28):.5f}")
np.save("work/cache/sizepred_27.npy", s27); np.save("work/cache/sizepred_28.npy", s28)
