"""Row-independent blend check: candWH weights with members averaged as (a) ranks over the scored set [current], (b) probabilities, (c) log-odds.
Bags: seeds averaged the same way as the members. Folds 28 (lockbox excluded) and gap; request bootstrap of (b)/(c) vs (a)."""
import sys, os, numpy as np
sys.argv = ["x", "swap"]; os.environ["SWAP"] = "hx=hgb"
exec(open("loop/wopt2.py").read().split("K = list(WC)")[0])
from sklearn.metrics import roc_auc_score
W = dict(t15=.4, n3=.05, dx3=.15, dx5=.1, dn3=.1, hx=.2)
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
for fold in ("28", "g"):
    Mr, y, rq = members(fold, swap="hx=hgb")
    v = d == np.datetime64("2026-10-28"); keep = ~lb
    import polars as _pl
    # rebuild member lists to load raw probabilities
    src = {}
    def raw(fold):
        global R
        out = {}
        Rsave = None
        return out
    # reuse members() with a raw loader: monkeypatch rankdata in scope
    import scipy.stats as ss
    globals()["rankdata"] = lambda x: x * len(x)        # members() computes rankdata(p)/n -> p
    Mp, _, _ = members(fold, swap="hx=hgb")
    globals()["rankdata"] = lambda x: lg(x) * len(x)    # -> log-odds
    Ml, _, _ = members(fold, swap="hx=hgb")
    globals()["rankdata"] = ss.rankdata
    a = sum(W[k] * Mr[k] for k in W); b = sum(W[k] * Mp[k] for k in W); c = sum(W[k] * Ml[k] for k in W)
    for nm, x in (("prob", b), ("logit", c)):
        D, lo, hi = boot(y, rq, a, x); print(f"fold {fold}: rank-avg {roc_auc_score(y, a):.5f} -> {nm}-avg {roc_auc_score(y, x):.5f} diff {D:+.5f} [{lo:+.5f},{hi:+.5f}]", flush=True)
