"""subs/candW.csv = candTB_novec members with blend weights fitted on 27 Oct (Round 4 #19, ACCEPT; lockbox +0.00029 / +0.00029).
Weights: novec .50, nn3 .05, d-xgb3 .20, d-xgb5 .15, d-nn3 .10 (xgb5, lgb3, d-lgb3 -> 0). Same test files as candTB_novec. Never touches other subs."""
import polars as pl, numpy as np, hashlib
from scipy.stats import rankdata
s = pl.read_csv("data/sample_submission.csv"); N = len(s)
def r(n):
    d = pl.read_csv(f"subs/{n}.csv"); assert d.columns == ["id", "watched"] and len(d) == N and (d["id"] == s["id"]).all() and np.isfinite(d["watched"].to_numpy()).all(), n
    return rankdata(d["watched"].to_numpy()) / N
bag = lambda L: np.mean([r(n) for n in L], 0); md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
keep = ("subs/candT.csv", "subs/candTB.csv", "subs/candTB_novec.csv"); before = {p: md5(p) for p in keep}
M = dict(t15=bag([f"T_novec_s{k}" for k in range(3)]), x5=bag(["xgb5", "A_xgb5_s1", "A_xgb5_s2"]), l3=bag(["lgb3", "A_lgb3_s1", "A_lgb3_s2"]),
         n3=bag(["nn3"] + [f"A_nn3_s{k}" for k in range(1, 8)]), dx3=bag(["d75_xgb3", "d75_xgb3_s1", "d75_xgb3_s2"]), dx5=bag(["d75_xgb5", "d75_xgb5_s1", "d75_xgb5_s2"]),
         dl3=bag(["d75_lgb3", "d75_lgb3_s1", "d75_lgb3_s2"]), dn3=bag(["d75_nn3"] + [f"d75_nn3_s{k}" for k in range(1, 8)]))
W0 = dict(t15=.2, x5=.2, l3=.05, n3=.05, dx3=.2, dx5=.2, dl3=.05, dn3=.05); W = dict(t15=.5, x5=0, l3=0, n3=.05, dx3=.2, dx5=.15, dl3=0, dn3=.1)
old = pl.read_csv("subs/candTB_novec.csv")["watched"].to_numpy(); assert np.abs(sum(W0[k] * M[k] for k in M) - old).max() < 1e-12   # member files reproduce candTB_novec
assert abs(sum(W.values()) - 1) < 1e-12
p = sum(W[k] * M[k] for k in M); pl.DataFrame({"id": s["id"], "watched": p}).write_csv("subs/candW.csv")
c = pl.read_csv("subs/candW.csv"); v = c["watched"].to_numpy()
assert c.columns == list(s.columns) and len(c) == N == 1037090 and c["id"].n_unique() == N and (c["id"] == s["id"]).all() and np.isfinite(v).all() and 0 <= v.min() and v.max() <= 1
assert all(md5(p_) == h for p_, h in before.items())
sp = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]
print(f"candW OK rows {N}, ids in sample order, finite, range [{v.min():.6f}, {v.max():.6f}] | spearman vs candTB_novec {sp(v, old):.5f} | md5 {md5('subs/candW.csv')} | other subs unchanged")
