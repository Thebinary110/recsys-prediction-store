"""subs/candTB_novec.csv = candTB with the tune15 3-seed bag replaced by the novec 3-seed bag; everything else identical.
candT_novec = .4 xgb5 bag + .1 lgb3 bag + .1 nn3 bag + .4 novec bag (candT formula, verified to 2e-16 against subs/candT.csv)
candTB_novec = .5 candT_novec + .5 D (D exactly as work/blend_candTB.py). Never touches subs/candT.csv or subs/candTB.csv."""
import polars as pl, numpy as np, hashlib, re
from scipy.stats import rankdata
s = pl.read_csv("data/sample_submission.csv"); N = len(s)
def r(n):
    d = pl.read_csv(f"subs/{n}.csv"); assert d.columns == ["id", "watched"] and len(d) == N and (d["id"] == s["id"]).all() and np.isfinite(d["watched"].to_numpy()).all(), n
    return rankdata(d["watched"].to_numpy()) / N
bag = lambda L: np.mean([r(n) for n in L], 0)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
before = {p: md5(p) for p in ("subs/candT.csv", "subs/candTB.csv")}
# 3. refit configuration: each novec refit must have used exactly the novec drop list (no raw vector dims) and tune15 params
nv = set(open("loop/novec_drop.txt").read().strip().split(","))
assert len(nv) == 452 and all(re.fullmatch(r"feature(2[6-9]|3[0-2]|4[0-6])_\d+", c) for c in nv - {"feature5", "feature18", "feature24", "feature23"})
for k in range(3):
    lg = open(f"runs/T_novec_s{k}/log.txt").read(); print(f"T_novec_s{k}:", " | ".join(l[20:] for l in lg.strip().splitlines() if "VAL AUC" in l or "full" in l or "wrote" in l))
rest = .4 * bag(["xgb5", "A_xgb5_s1", "A_xgb5_s2"]) + .1 * bag(["lgb3", "A_lgb3_s1", "A_lgb3_s2"]) + .1 * bag(["nn3"] + [f"A_nn3_s{k}" for k in range(1, 8)])
T15, NV = bag([f"T_tune15_s{k}" for k in range(3)]), bag([f"T_novec_s{k}" for k in range(3)])
assert np.abs(rest + .4 * T15 - pl.read_csv("subs/candT.csv")["watched"].to_numpy()).max() < 1e-12      # formula check
D = .4 * bag(["d75_xgb3", "d75_xgb3_s1", "d75_xgb3_s2"]) + .4 * bag(["d75_xgb5", "d75_xgb5_s1", "d75_xgb5_s2"]) + .1 * bag(["d75_lgb3", "d75_lgb3_s1", "d75_lgb3_s2"]) + .1 * bag(["d75_nn3"] + [f"d75_nn3_s{k}" for k in range(1, 8)])
old = pl.read_csv("subs/candTB.csv")["watched"].to_numpy(); assert np.abs(.5 * (rest + .4 * T15) + .5 * D - old).max() < 1e-12   # candTB formula check
p = .5 * (rest + .4 * NV) + .5 * D
pl.DataFrame({"id": s["id"], "watched": p}).write_csv("subs/candTB_novec.csv")
# 1-2. ids / order / range
c = pl.read_csv("subs/candTB_novec.csv"); v = c["watched"].to_numpy()
assert c.columns == list(s.columns) and len(c) == N == 1037090 and c["id"].n_unique() == N and (c["id"] == s["id"]).all() and np.isfinite(v).all() and 0 <= v.min() and v.max() <= 1
# 4. originals untouched
assert all(md5(p_) == h for p_, h in before.items()) and before["subs/candTB.csv"] == "a06a1a20802afec706ead2d9bb54828a"
sp = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]
print(f"candTB_novec OK rows {N} ids = sample order, finite, range [{v.min():.6f}, {v.max():.6f}]")
print(f"spearman vs candTB {sp(v, old):.5f} | novec bag vs tune15 bag {sp(NV, T15):.5f} | candTB / candT md5 unchanged")
