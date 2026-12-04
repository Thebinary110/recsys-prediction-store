"""Production-facing measurements of the row-only solution, from the saved fold predictions (no model is trained here).

Run from the project root (needs runs/*/val_pred.npy, work/cache/train.feather, data/train.parquet, loop/lockbox_28.npy):
    python report/production.py
Writes report/data/production.json: calibration, ranking inside a request, cold start and hour-of-day stability.
request_id is used here only to group labelled validation rows for evaluation; no model reads it.
"""
import json, os, numpy as np, pandas as pd, polars as pl
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.linear_model import LogisticRegression

T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"])
d = T["date"].to_numpy(); yy = T["watched"].to_numpy()
raw = pl.read_parquet("data/train.parquet", columns=["feature18", "feature23", "feature1"])
post = raw["feature18"]; creator = raw["feature23"]; hour = raw["feature1"].dt.hour().to_numpy()
lb28 = np.load("loop/lockbox_28.npy")
FOLDS = {"27": ("2026-10-27", "2026-10-27"), "28": ("2026-10-28", "2026-10-28"), "gap": ("2026-10-28", "2026-10-27")}
W = dict(t15=.25, n3=.05, dx3=.15, dx5=.05, dn3=.1, hgb=.2, ag=.2)


def runs(fold):
    if fold == "gap":
        g = lambda m, k=3: [f"g_{m}_s{s}" for s in range(k)]
        L = dict(n3=g("nn3", 8), dx3=g("dxgb3"), dx5=g("dxgb5"), dn3=g("dnn3", 8), l3=g("lgb3"), dl3=g("dlgb3")); f = "g"
    else:
        f = fold; hn, hl = ("nn3_27", "lgb3_27") if f == "27" else ("nn3", "lgb3")
        L = dict(n3=[hn] + [f"nn3_s{s}_{f}" for s in range(1, 8)], dx3=[f"fc_s0.75_{f}", f"fc75_s1_{f}", f"fc75_s2_{f}"],
                 dx5=[f"fc_xgb5_{f}", f"fc5_s1_{f}", f"fc5_s2_{f}"], dn3=[f"fc_nn3_{f}"] + [f"fcnn_s{s}_{f}" for s in range(1, 8)],
                 l3=[hl, f"lgb3_s1_{f}", f"lgb3_s2_{f}"], dl3=[f"fc_lgb3_{f}", f"fclgb_s1_{f}", f"fclgb_s2_{f}"])
    L["t15"] = [f"L_novec_s{s}_{f}" for s in range(3)]; L["hgb"] = [f"L_hgb_s{s}_{f}" for s in range(3)]; L["ag"] = [f"L_ag_s0_{f}"]
    return L


lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
sg = lambda z: 1 / (1 + np.exp(-z))


def calib(y, p, bins=20):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    n = np.bincount(b, minlength=bins); mp = np.bincount(b, p, bins) / n; mo = np.bincount(b, y, bins) / n
    base = float(y.mean())
    return {"mean_pred": float(p.mean()), "watch_rate": base, "ece": float((n / n.sum() * np.abs(mp - mo)).sum()),
            "log_loss": float(log_loss(y, p)), "log_loss_prior": float(log_loss(y, np.full(len(y), base))), "brier": float(brier_score_loss(y, p)),
            "bin_pred": mp.tolist(), "bin_obs": mo.tolist()}


def within(y, rq, s):
    """Ranking inside a request: requests with at least one watched and one unwatched row."""
    df = pd.DataFrame({"rq": rq, "y": y, "s": s})
    df["r"] = df.groupby("rq")["s"].rank(method="average")
    g = df.groupby("rq").agg(n=("y", "size"), pos=("y", "sum"), rs=("r", lambda x: 0.0)).drop(columns="rs")
    g["rpos"] = df[df.y == 1].groupby("rq")["r"].sum(); g = g[(g.pos > 0) & (g.pos < g.n)].copy()
    g["pairs"] = g.pos * (g.n - g.pos); g["u"] = g.rpos - g.pos * (g.pos + 1) / 2; g["auc"] = g.u / g.pairs
    top = df.loc[df.groupby("rq")["s"].idxmax()].set_index("rq")["y"]; g["hit"] = top.reindex(g.index).to_numpy(); g["rand"] = g.pos / g.n
    out = {"requests": int(len(g)), "rows": int(g.n.sum()), "auc_macro": float(g.auc.mean()), "auc_pooled": float(g.u.sum() / g.pairs.sum()),
           "hit1": float(g.hit.mean()), "hit1_random": float(g.rand.mean()), "pairs": int(g.pairs.sum()), "by_size": {}}
    for lab, lo, hi in (("2-4", 2, 4), ("5-9", 5, 9), ("10-19", 10, 19), ("20+", 20, 10 ** 9)):
        k = g[(g.n >= lo) & (g.n <= hi)]
        if len(k): out["by_size"][lab] = {"requests": int(len(k)), "auc_macro": float(k.auc.mean()), "hit1": float(k.hit.mean()), "hit1_random": float(k.rand.mean())}
    return out


out = {"folds": {}}; platt = None
for fold, (day, hist) in FOLDS.items():
    v = d == np.datetime64(day); y = yy[v]; n = int(v.sum())
    def P(r):
        p = np.load(f"runs/{r}/val_pred.npy").astype(np.float64); assert len(p) == n and np.isfinite(p).all(), r
        return p
    L = runs(fold); Z = {k: np.mean([lg(P(r)) for r in rs], 0) for k, rs in L.items()}
    z = sum(W[k] * Z[k] for k in W); single = lg(P(L["t15"][0]))
    keep = np.ones(n, bool) if fold == "27" else ~lb28
    rq = T["request_id"].filter(pl.Series(v)).cast(pl.Categorical).to_physical().to_numpy()
    A = lambda s, m=keep: float(roc_auc_score(y[m], s[m]))
    F = {"rows_scored": int(keep.sum()), "auc": {"blend": A(z), "xgb_single": A(single), "xgb_bag": A(Z["t15"]), "dxgb_single": A(lg(P(L["dx3"][0]))),
                                                   "lgb_single": A(lg(P(L["l3"][0]))), "dlgb_single": A(lg(P(L["dl3"][0])))}}
    # calibration, as scored and after a two-parameter logistic map fitted on 27 Oct
    F["calibration"] = {"blend": calib(y[keep], sg(z[keep])), "xgb_single": calib(y[keep], sg(single[keep]))}
    if fold == "27":
        platt = {k: LogisticRegression(C=1e6).fit(s[:, None], y) for k, s in (("blend", z), ("xgb_single", single))}
        out["platt"] = {k: {"slope": float(m.coef_[0, 0]), "intercept": float(m.intercept_[0])} for k, m in platt.items()}
    else:
        F["calibration_mapped"] = {k: calib(y[keep], platt[k].predict_proba(s[keep][:, None])[:, 1]) for k, s in (("blend", z), ("xgb_single", single))}
    # ranking inside a request
    yk, rk = y[keep], rq[keep]; pos = int(yk.sum()); neg = int(len(yk) - pos)
    F["within"] = {"blend": within(yk, rk, z[keep]), "xgb_single": within(yk, rk, single[keep])}
    xr = {"27": "xr8_27", "28": "xr8"}.get(fold)
    if xr:
        px = P(xr); F["auc"]["crossrow_xgb"] = A(px); F["within"]["crossrow_xgb"] = within(yk, rk, px[keep])
    F["pairs_total"] = pos * neg; F["pairs_within_share"] = F["within"]["blend"]["pairs"] / (pos * neg)
    sz = pd.Series(rk).map(pd.Series(rk).value_counts()).to_numpy()
    F["rows_in_multirow_requests"] = float((sz > 1).mean()); F["requests"] = int(len(np.unique(rk)))
    # cold start: validation rows by how many training rows their post has
    tr = d < np.datetime64(hist); cnt = pl.DataFrame({"k": post.filter(pl.Series(tr))}).group_by("k").agg(pl.len().alias("c"))
    c = pl.DataFrame({"k": post.filter(pl.Series(v))}).join(cnt, on="k", how="left")["c"].fill_null(0).to_numpy()
    F["cold"] = []
    for lab, lo, hi in (("0 (new post)", 0, 0), ("1-9", 1, 9), ("10-99", 10, 99), ("100-999", 100, 999), ("1,000+", 1000, 10 ** 9)):
        m = keep & (c >= lo) & (c <= hi)
        F["cold"].append({"bucket": lab, "share": float(m.sum() / keep.sum()), "watch_rate": float(y[m].mean()), "auc_blend": A(z, m), "auc_xgb_single": A(single, m)})
    cs = set(creator.filter(pl.Series(tr)).unique().to_list()); cu = ~np.isin(creator.filter(pl.Series(v)).to_numpy(), list(cs))
    F["unseen_creator_share"] = float((keep & cu).sum() / keep.sum()); F["auc_unseen_creator"] = A(z, keep & cu)
    # stability over the validation day
    h = hour[v]; F["by_hour"] = []
    for lo in range(0, 24, 6):
        m = keep & (h >= lo) & (h < lo + 6)
        if m.sum() > 20000: F["by_hour"].append({"hours": f"{lo:02d}-{lo + 6:02d}", "rows": int(m.sum()), "watch_rate": float(y[m].mean()), "auc_blend": A(z, m), "auc_xgb_single": A(single, m)})
    out["folds"][fold] = F
    print(fold, json.dumps({k: round(x, 5) for k, x in F["auc"].items()}), "| within", {k: (round(w["auc_macro"], 4), round(w["hit1"], 4)) for k, w in F["within"].items()},
          "| ece", round(F["calibration"]["blend"]["ece"], 5), flush=True)

os.makedirs("report/data", exist_ok=True)
json.dump(out, open("report/data/production.json", "w"), indent=1)
print("written report/data/production.json")
