"""Content-structure diagnostic (training days only, no model change).
1) Do the post vectors encode discrete groups that line up with the masked low-cardinality categorical columns?
   k-means (k=20) on each post vector; normalised mutual information with each string column of vocab 3-300.
2) Is there a user-side counterpart? Same for user vectors vs the same columns.
3) Does group MATCHING carry signal beyond the existing best similarity? For the strongest user/post vector pair, cluster both
   into a SHARED k-means space (k=20, fitted on the stacked vectors); watch rate when user group == post group vs !=, and the
   AUC of a 'same group' flag inside each decile of the existing best cosine (cos_feature30_feature46)."""
import numpy as np, polars as pl, json
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import normalized_mutual_info_score as nmi, roc_auc_score
meta = json.load(open("work/cache/meta.json")); cats = [c for c in meta["strs"] if 3 <= meta["cat_info"][c]["vocab"] <= 300]
T = pl.read_ipc("work/cache/train.feather"); T = T.filter(T["date"] < T["date"].max()); y = T["watched"].to_numpy()
rs = np.random.RandomState(0); ix = rs.choice(len(T), 200000, replace=False); S = T[ix]; ys = y[ix]
vec = lambda c, F=S: np.nan_to_num(F.select([f"{c}_{j}" for j in range(32)]).to_numpy())
print("1/2) NMI of 20-cluster vector groups with categorical columns (top 3 per vector)")
for c in [f"feature{i}" for i in list(range(26, 33)) + list(range(40, 47))]:
    g = MiniBatchKMeans(20, random_state=0, n_init=3).fit_predict(vec(c)); r = sorted(((nmi(S[k].to_numpy(), g), k) for k in cats), reverse=True)[:3]
    print(f"   {c}: " + "  ".join(f"{k} {v:.3f}" for v, k in r))
u, p = vec("feature30"), vec("feature46"); km = MiniBatchKMeans(20, random_state=0, n_init=3).fit(np.vstack([u, p])); same = (km.predict(u) == km.predict(p))
cos = pl.read_ipc("work/cache/train_x2.feather", columns=["cos_feature30_feature46"])["cos_feature30_feature46"].to_numpy(); cos = cos[np.where(T["date"].to_numpy() < np.datetime64("2026-10-28"))[0]][ix] if False else None
X2 = pl.read_ipc("work/cache/train_x2.feather", columns=["cos_feature30_feature46"]); dall = pl.read_ipc("work/cache/train.feather", columns=["date"])["date"].to_numpy()
cos = X2["cos_feature30_feature46"].to_numpy()[dall < dall.max()][ix]
print(f"3) shared-space groups (feature30 vs feature46): same group {same.mean():.1%} of rows, watch rate same {ys[same].mean():.4f} vs different {ys[~same].mean():.4f}")
dec = np.digitize(cos, np.quantile(cos, np.linspace(.1, .9, 9)))
aucs = [roc_auc_score(ys[dec == k], same[dec == k]) for k in range(10) if 0 < same[dec == k].mean() < 1 and ys[dec == k].sum() > 0]
print("   AUC of 'same group' within cosine deciles:", " ".join(f"{a:.3f}" for a in aucs))
