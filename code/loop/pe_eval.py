"""#36b evaluation: novec 3-seed slot (t15) vs the same slot with row-only estimates (TAG, default pe2), per fold (27 / 28 non-lockbox / gap):
 slot alone, inside the candW blend (fixed weights), inside the candWHA blend (fixed weights, + HistGBM + AutoGluon members).
PAIRED request bootstrap: the same resampled requests score incumbent and candidate. B=1000 on all rows; B=300 on segments (candWHA blend + slot):
 common hours 00-17, unseen post, seen user, unseen user, unseen user AND unseen post. Rank-average members as in loop/wopt2.py."""
import sys, os, numpy as np, polars as pl
src = open("loop/wopt2.py").read(); sys.argv = ["x", "pool"]; exec(src[:src.index("K = list(WC)")])
TAG = os.environ.get("TAG", "pe2"); SLOT = os.environ.get("SLOT", "t15"); raw = pl.read_parquet("data/train.parquet", columns=["feature18", "feature5", "feature1"]); hr = raw["feature1"].dt.hour().to_numpy()
WA = dict(t15=.25, n3=.05, dx3=.15, dx5=.05, dn3=.1, hx=.2, ag=.2); bl = lambda m, W: sum(w * m[k] for k, w in W.items())
for fold, sizes in (("27", "train 523,579 rows (25-26 Oct); val 27 Oct 00-23 h"), ("28", "train 1,044,697 rows (25-27 Oct); val 28 Oct 00-17 h, lockbox excluded"), ("g", "train 523,579 rows (25-26 Oct); val 28 Oct 00-17 h, lockbox excluded")):
    M, y, rq = members(fold, swap="hx=hgb,ag=ag"); M2, _, _ = members(fold, swap=f"hx=hgb,ag=ag,{SLOT}={TAG}"); ns = len([s for s in range(3) if os.path.exists(f"runs/L_{TAG}_s{s}_{fold}/val_pred.npy")])
    v = d == np.datetime64("2026-10-27" if fold == "27" else "2026-10-28"); trm = d < np.datetime64("2026-10-27" if fold in ("27", "g") else "2026-10-28"); keep = np.ones(v.sum(), bool) if fold == "27" else ~lb
    sn = lambda c: (raw[c].filter(pl.Series(v)).is_in(raw[c].filter(pl.Series(trm)).drop_nulls().unique().implode()).fill_null(False)).to_numpy()[keep]
    sp, su, ch = sn("feature18"), sn("feature5"), (hr[v] < 18)[keep]
    print(f"\nfold {fold} ({sizes}); {TAG} seeds {ns}; rows {len(y)}", flush=True)
    C = (("slot alone (3-seed bag)", M[SLOT], M2[SLOT]), ("in candW blend", bl(M, {k: w for k, w in WC.items() if w}), bl(M2, {k: w for k, w in WC.items() if w})), ("in candWHA blend", bl(M, WA), bl(M2, WA)))
    for nm, a, b in C:
        D, lo, hi = boot(y, rq, a, b, 1000); print(f"  ALL ROWS  {nm:24s} {roc_auc_score(y, a):.5f} -> {roc_auc_score(y, b):.5f} diff {D:+.5f} [{lo:+.5f},{hi:+.5f}] (B=1000)", flush=True)
    for sg, m in (("hours 00-17", ch), ("unseen post", ~sp), ("seen user", su), ("unseen user", ~su), ("unseen user + unseen post", ~su & ~sp)):
        if m.all() or m.sum() < 3000: print(f"  {sg}: {'= all rows' if m.all() else 'too few rows'}"); continue
        for nm, a, b in (C[0], C[2]):
            D, lo, hi = boot(y[m], rq[m], a[m], b[m], 300); print(f"  {sg:26s} share {m.mean():.3f} | {nm:24s} {roc_auc_score(y[m], a[m]):.5f} -> {roc_auc_score(y[m], b[m]):.5f} diff {D:+.5f} [{lo:+.5f},{hi:+.5f}]", flush=True)
