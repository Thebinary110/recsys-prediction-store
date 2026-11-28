"""Round 6 diagnosis: candW and its members by post / creator coldness, folds 28 (lockbox excluded) and gap; test-like reweighting."""
import sys, os, numpy as np, polars as pl
sys.argv = ["x", "swap"]; os.environ.setdefault("SWAP", "")
src = open("loop/wopt2.py").read().split("K = list(WC)")[0]; exec(src)
from sklearn.metrics import roc_auc_score
for fold, x2 in (("28", "x2"), ("g", "x2g")):
    v = d == np.datetime64("2026-10-28"); keep = ~lb
    C = pl.read_ipc(f"work/cache/train_{x2}.feather", columns=["ten_feature18", "ten_feature23"]).filter(pl.Series(v)).to_numpy()[keep]
    M, y, rq = members(fold); w = sum(WC[k] * M[k] for k in WC)
    up, uc = C[:, 0] <= 0, C[:, 1] <= 0
    segs = dict(all=np.ones(len(y), bool), post_seen=~up, post_unseen=up, creator_unseen=uc)
    print(f"fold {fold}: unseen post {up.mean():.3f}, unseen creator {uc.mean():.3f}")
    for k in ["candW", "t15", "dx3", "dx5", "n3", "dn3", "x5", "l3", "dl3"]:
        p = w if k == "candW" else M[k]
        print(f"  {k:6s} " + " ".join(f"{s} {roc_auc_score(y[m], p[m]):.5f}" for s, m in segs.items()))
    # test-like mix: unseen-post share 0.20 (test days 0.01-0.23, mean ~0.16-0.2); weight rows to that share
    for share in (0.16, 0.23):
        sw = np.where(up, share / up.mean(), (1 - share) / (1 - up.mean()))
        print(f"  reweighted unseen-post share {share}: " + " ".join(f"{k} {roc_auc_score(y, (w if k=='candW' else M[k]), sample_weight=sw):.5f}" for k in ["candW", "t15", "dx3", "dx5", "dn3", "x5"]))
