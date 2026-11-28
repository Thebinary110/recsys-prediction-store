import polars as pl, numpy as np, hashlib
from scipy.stats import rankdata
s = pl.read_csv("data/sample_submission.csv"); N = len(s)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest(); before = {p: md5(p) for p in ("subs/xrb3.csv", "subs/xrb4.csv")}
def rd(n):
    d = pl.read_csv(f"subs/{n}.csv"); assert d.columns == ["id", "watched"] and len(d) == N and (d["id"] == s["id"]).all() and np.isfinite(d["watched"].to_numpy()).all(), n
    return rankdata(d["watched"].to_numpy()) / N
for k in (1, 2): print(open(f"runs/XR_x8f_s{k}/log.txt").read().strip().replace("\n", " | ")[-260:])
x8, bag8, xf = rd("xr8f"), np.mean([rd("xr8f"), rd("XR_x8f_s1"), rd("XR_x8f_s2")], 0), rd("xf1f")
x3 = pl.read_csv("subs/xrb3.csv")["watched"].to_numpy(); x4 = pl.read_csv("subs/xrb4.csv")["watched"].to_numpy()
assert np.abs(.7 * rankdata(x3) / N + .3 * xf - x4).max() < 1e-12            # xrb4 formula
x3b = x3 + .601 * (bag8 - x8)                                                   # xr8 slot -> 3-seed bag, all else identical
p = .7 * rankdata(x3b) / N + .3 * xf
pl.DataFrame({"id": s["id"], "watched": p}).write_csv("subs/xrb5.csv")
c = pl.read_csv("subs/xrb5.csv"); v = c["watched"].to_numpy()
assert c.columns == list(s.columns) and len(c) == N and c["id"].n_unique() == N and (c["id"] == s["id"]).all() and np.isfinite(v).all() and 0 <= v.min() and v.max() <= 1
assert all(md5(p_) == h for p_, h in before.items())
sp = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]
print(f"xrb5 OK rows {N}, ids = sample order, range [{v.min():.6f},{v.max():.6f}] | spearman vs xrb4 {sp(v, x4):.6f} | seed spearman s0-s1 {sp(x8, rd('XR_x8f_s1')):.5f} | xrb3/xrb4 md5 unchanged | md5 {md5('subs/xrb5.csv')}")
