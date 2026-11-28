"""subs/candWHA.csv = candWH + AutoGluon (Round 7 #29), ROW-INDEPENDENT: every member's test probability -> log-odds, seed bags and the blend are weighted means of
log-odds per row, output = sigmoid. No rank / normalisation over the test file, so each row's score depends only on that row
(host rule: rows scored independently). Weights = candWH (novec .40, nn3 .05, d-xgb3 .15, d-xgb5 .10, d-nn3 .10, hgb .20).
Validation (loop/rowblend.py): logit-avg vs rank-avg 28 +0.00001 [-0.00000,+0.00003], gap +0.00003 [+0.00000,+0.00005]."""
import polars as pl, numpy as np, hashlib
from scipy.stats import rankdata
s = pl.read_csv("data/sample_submission.csv"); N = len(s)
def lg(n):
    d = pl.read_csv(f"subs/{n}.csv"); p = d["watched"].to_numpy().astype(np.float64)
    assert d.columns == ["id", "watched"] and len(d) == N and (d["id"] == s["id"]).all() and np.isfinite(p).all(), n
    p = np.clip(p, 1e-7, 1 - 1e-7); return np.log(p / (1 - p))
bag = lambda L: np.mean([lg(n) for n in L], 0); md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
keep = ("subs/candT.csv", "subs/candTB.csv", "subs/candTB_novec.csv", "subs/candW.csv", "subs/candWH.csv", "subs/candWHL.csv"); before = {p: md5(p) for p in keep}
M = dict(t15=bag([f"T_novec_s{k}" for k in range(3)]), n3=bag(["nn3"] + [f"A_nn3_s{k}" for k in range(1, 8)]),
         dx3=bag(["d75_xgb3", "d75_xgb3_s1", "d75_xgb3_s2"]), dx5=bag(["d75_xgb5", "d75_xgb5_s1", "d75_xgb5_s2"]),
         dn3=bag(["d75_nn3"] + [f"d75_nn3_s{k}" for k in range(1, 8)]), hx=bag([f"T_hgb_s{k}" for k in range(3)]), ag=bag(["T_ag_full"]))
W = dict(t15=.25, n3=.05, dx3=.15, dx5=.05, dn3=.1, hx=.2, ag=.2); assert abs(sum(W.values()) - 1) < 1e-12
z = sum(W[k] * M[k] for k in W); p = 1 / (1 + np.exp(-z))
# row-independence check: score a shuffled subset alone -> identical values
idx = np.random.default_rng(0).permutation(N)[:5000]; z2 = sum(W[k] * M[k][idx] for k in W); assert np.array_equal(1 / (1 + np.exp(-z2)), p[idx])
pl.DataFrame({"id": s["id"], "watched": p}).write_csv("subs/candWHA.csv")
c = pl.read_csv("subs/candWHA.csv"); v = c["watched"].to_numpy(); wh = pl.read_csv("subs/candWHL.csv")["watched"].to_numpy()
assert c.columns == list(s.columns) and len(c) == N == 1037090 and c["id"].n_unique() == N and (c["id"] == s["id"]).all() and np.isfinite(v).all() and 0 < v.min() and v.max() < 1
assert all(md5(p_) == h for p_, h in before.items())
sp = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]
print(f"candWHA OK rows {N}, ids in sample order, finite, range [{v.min():.6f}, {v.max():.6f}], mean {v.mean():.4f} | spearman vs candWHL {sp(v, wh):.5f} | md5 {md5('subs/candWHA.csv')} | other subs unchanged")
