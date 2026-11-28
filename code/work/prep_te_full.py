"""ELIGIBLE: training-history alignment for the target-statistic features (te_* / ten_* of prep2.py's 12 id columns).
Baseline (x2): a train row on day d uses labels of days < d only (thin history), while validation / test rows use every
training day. Here, for one fold (training days < VALDAY), every TRAINING row uses all of the fold's training rows except
those of its own USER (EXCL=user; request-only exclusion leaks):  te = (S_k - s_k,req + PRIOR*m0) / (N_k - n_k,req + PRIOR),  ten = log1p(N_k - n_k,req).
Validation-day rows keep the x2 values (they already use all days < VALDAY). Same PRIOR (30) and same raw-id keys.
Output: work/cache/train_x17v<dd>.feather = x2 with te_/ten_ replaced on rows before VALDAY (later rows unchanged; never
used by that fold). No validation label enters any training feature. Prints a train-vs-validation drift table before/after."""
import polars as pl, numpy as np, sys, os
from scipy.stats import ks_2samp
try:
    import setproctitle; setproctitle.setproctitle("tissues-ml-run-graph")
except Exception: pass
VALDAY = sys.argv[1]; dd = VALDAY[-2:]; PRIOR = 30.0
TE = ["feature18", "feature23", "feature20", "feature12", "feature9", "feature7", "feature10", "feature14", "feature19", "feature11", "feature6", "feature21"]
T = pl.read_ipc("work/cache/train.feather", columns=["date", "watched", "request_id"]); d = T["date"].to_numpy(); vd = np.datetime64(VALDAY); tr, va = d < vd, d == vd
y = T["watched"].to_numpy().astype(np.float64); raw = pl.read_parquet("data/train.parquet", columns=TE); X = pl.read_ipc("work/cache/train_x2.feather")
EXCL = os.environ.get("EXCL", "user")           # rows excluded from a training row's own statistics: its user (default) or only its request
# request-only exclusion LEAKS (val AUC 0.768): the same user meets the same post / creator in other requests with a related label
U = pl.read_parquet("data/train.parquet", columns=["feature5"])["feature5"]
GRP = T["request_id"] if EXCL == "request" else pl.when(U.is_null()).then(T["request_id"]).otherwise(U).alias("g") if False else pl.DataFrame({"u": U, "r": T["request_id"]}).select(pl.coalesce("u", "r"))["u"]
m0 = y[tr].mean(); new = {}; TAG = "k"; KF = 5; FOLD = (GRP.hash(seed=3) % KF).to_numpy()    # folds grouped by user (null user -> request)
for c in TE:
    # K-fold out-of-fold statistics: leave-one-group-out leaks (a row's own label shifts its value: te = (S - s_own)/(N - n_own),
    # val AUC 0.767 with best_iter 0). Here a row's value is shared by its whole fold, so its own label cannot be decoded.
    kk = raw[c].filter(pl.Series(tr)); fo = FOLD[tr]; N = np.zeros(int(tr.sum())); S = np.zeros(int(tr.sum()))
    for q in range(KF):
        st = pl.DataFrame({"k": kk.filter(pl.Series(fo != q)), "y": y[tr][fo != q]}).drop_nulls("k").group_by("k").agg(pl.len().alias("n"), pl.col("y").sum().alias("s"))
        j = pl.DataFrame({"k": kk.filter(pl.Series(fo == q))}).join(st, on="k", how="left"); N[fo == q] = j["n"].fill_null(0).to_numpy() * KF / (KF - 1); S[fo == q] = j["s"].fill_null(0).to_numpy() * KF / (KF - 1)
    nul = kk.is_null().to_numpy()
    te = (S + PRIOR * m0) / (N + PRIOR); te[nul] = np.nan; N[nul] = 0; te[N == 0] = np.nan          # x2 gives NaN when the key has no history
    a = X[f"te_{c}"].to_numpy().copy(); b = X[f"ten_{c}"].to_numpy().copy(); old_a, old_b = a[tr].copy(), b[tr].copy()
    a[tr] = te.astype(np.float32); b[tr] = np.log1p(N).astype(np.float32); new[f"te_{c}"], new[f"ten_{c}"] = a, b
    fin = lambda v: v[np.isfinite(v)]
    print(f"{c:10s} coverage train old {np.isfinite(old_a).mean():.3f} new {np.isfinite(a[tr]).mean():.3f} val {np.isfinite(a[va]).mean():.3f} | "
          f"ten mean train old {old_b.mean():.2f} new {b[tr].mean():.2f} val {b[va].mean():.2f} | KS(train, val) te old {ks_2samp(fin(old_a), fin(a[va])).statistic:.3f} new {ks_2samp(fin(a[tr]), fin(a[va])).statistic:.3f}; "
          f"ten old {ks_2samp(old_b, b[va]).statistic:.3f} new {ks_2samp(b[tr], b[va]).statistic:.3f}", flush=True)
X.with_columns([pl.Series(k, v) for k, v in new.items()]).write_ipc(f"work/cache/train_x17{TAG}v{dd}.feather"); print("written", dd)
