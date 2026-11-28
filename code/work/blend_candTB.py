"""subs/candTB.csv = .5 candT.csv (already a rank blend) + .5 distilled bags (.4 xgb3 x3, .4 xgb5 x3, .1 lgb3 x3, .1 nn3 x8; ranks / N), exactly as validated in eval_tb.py."""
import polars as pl, numpy as np
from scipy.stats import rankdata
s = pl.read_csv("data/sample_submission.csv"); N = len(s)
def r(n):
    d = pl.read_csv(f"subs/{n}.csv"); assert d.columns == ["id", "watched"] and len(d) == N and (d["id"] == s["id"]).all() and np.isfinite(d["watched"].to_numpy()).all(), n
    return rankdata(d["watched"].to_numpy()) / N
bag = lambda L: np.mean([r(n) for n in L], 0)
D = .4 * bag(["d75_xgb3", "d75_xgb3_s1", "d75_xgb3_s2"]) + .4 * bag(["d75_xgb5", "d75_xgb5_s1", "d75_xgb5_s2"]) + .1 * bag(["d75_lgb3", "d75_lgb3_s1", "d75_lgb3_s2"]) + .1 * bag(["d75_nn3"] + [f"d75_nn3_s{k}" for k in range(1, 8)])
cT = pl.read_csv("subs/candT.csv"); assert (cT["id"] == s["id"]).all(); t = cT["watched"].to_numpy(); assert t.min() > 0 and t.max() <= 1
p = .5 * t + .5 * D; pl.DataFrame({"id": s["id"], "watched": p}).write_csv("subs/candTB.csv")
c = pl.read_csv("subs/candTB.csv"); v = c["watched"].to_numpy()
assert c.columns == list(s.columns) and len(c) == N == 1037090 and c["id"].n_unique() == N and (c["id"] == s["id"]).all() and np.isfinite(v).all() and 0 <= v.min() and v.max() <= 1
print(f"candTB OK rows {N} range [{v.min():.6f}, {v.max():.6f}]  spearman vs candT {np.corrcoef(rankdata(v), rankdata(t))[0, 1]:.5f}  vs D {np.corrcoef(rankdata(v), rankdata(D))[0, 1]:.5f}")
