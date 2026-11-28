"""subs/candWH.csv = candW members + 3-seed hard HistGBM bag (T_hgb_s0-2, novec features), weights from the Round 6 #27 pool fit on 27 Oct:
novec .40, nn3 .05, d-xgb3 .15, d-xgb5 .10, d-nn3 .10, hgb .20. #27 was a near-miss REJECT under the loop rule; built on the user's instruction (11-21).
Checks: candW reproduced from the same member files (hgb weight 0); refit validation passes equal the evaluated fold-28 runs; never touches other subs."""
import polars as pl, numpy as np, hashlib
from scipy.stats import rankdata
s = pl.read_csv("data/sample_submission.csv"); N = len(s)
def r(n):
    d = pl.read_csv(f"subs/{n}.csv"); assert d.columns == ["id", "watched"] and len(d) == N and (d["id"] == s["id"]).all() and np.isfinite(d["watched"].to_numpy()).all(), n
    return rankdata(d["watched"].to_numpy()) / N
bag = lambda L: np.mean([r(n) for n in L], 0); md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
keep = ("subs/candT.csv", "subs/candTB.csv", "subs/candTB_novec.csv", "subs/candW.csv"); before = {p: md5(p) for p in keep}
for k in range(3):                                                            # refit validation pass (days < 28 -> 28 Oct) = evaluated run
    a, b = np.load(f"runs/T_hgb_s{k}/val_pred.npy"), np.load(f"runs/L_hgb_s{k}_28/val_pred.npy"); assert np.abs(a - b).max() < 1e-6, k
M = dict(t15=bag([f"T_novec_s{k}" for k in range(3)]), n3=bag(["nn3"] + [f"A_nn3_s{k}" for k in range(1, 8)]),
         dx3=bag(["d75_xgb3", "d75_xgb3_s1", "d75_xgb3_s2"]), dx5=bag(["d75_xgb5", "d75_xgb5_s1", "d75_xgb5_s2"]),
         dn3=bag(["d75_nn3"] + [f"d75_nn3_s{k}" for k in range(1, 8)]), hx=bag([f"T_hgb_s{k}" for k in range(3)]))
WC = dict(t15=.5, n3=.05, dx3=.2, dx5=.15, dn3=.1, hx=0); W = dict(t15=.4, n3=.05, dx3=.15, dx5=.1, dn3=.1, hx=.2)
cw = pl.read_csv("subs/candW.csv")["watched"].to_numpy(); assert np.abs(sum(WC[k] * M[k] for k in M) - cw).max() < 1e-12   # members reproduce candW
assert abs(sum(W.values()) - 1) < 1e-12
p = sum(W[k] * M[k] for k in M); pl.DataFrame({"id": s["id"], "watched": p}).write_csv("subs/candWH.csv")
c = pl.read_csv("subs/candWH.csv"); v = c["watched"].to_numpy()
assert c.columns == list(s.columns) and len(c) == N == 1037090 and c["id"].n_unique() == N and (c["id"] == s["id"]).all() and np.isfinite(v).all() and 0 <= v.min() and v.max() <= 1
assert all(md5(p_) == h for p_, h in before.items())
sp = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]
print(f"candWH OK rows {N}, ids in sample order, finite, range [{v.min():.6f}, {v.max():.6f}] | spearman vs candW {sp(v, cw):.5f}, hgb bag vs candW {sp(M['hx'], cw):.4f} | md5 {md5('subs/candWH.csv')} | other subs unchanged")
