"""#29 against the true reference candWH (weights novec .40/nn3 .05/dx3 .15/dx5 .10/dn3 .10/hgb .20) -> candWHA (pool fit: t15 .25, n3 .05, dx3 .15, dx5 .05, dn3 .10, hgb .20, ag .20).
Rank averaging inside the evaluator as in all loop scoring; env LOCK=1 scores the lockbox (once)."""
import sys, os, numpy as np
sys.argv = ["x", "swap"]; os.environ["SWAP"] = "hx=hgb,ag=ag"
exec(open("loop/wopt2.py").read().split("K = list(WC)")[0])
A = dict(t15=.4, n3=.05, dx3=.15, dx5=.1, dn3=.1, hx=.2); B = dict(t15=.25, n3=.05, dx3=.15, dx5=.05, dn3=.1, hx=.2, ag=.2)
for fold in ("28", "g"):
    M, y, rq = members(fold, swap="hx=hgb,ag=ag"); a = sum(A[k] * M[k] for k in A); b = sum(B[k] * M[k] for k in B); D, lo, hi = boot(y, rq, a, b)
    print(f"fold {fold}{' LOCKBOX' if os.environ.get('LOCK') else ''}: candWH {roc_auc_score(y, a):.5f} -> candWHA {roc_auc_score(y, b):.5f} diff {D:+.5f} [{lo:+.5f},{hi:+.5f}]", flush=True)
