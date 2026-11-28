"""Leak-free row counts. rs_nan: missing values in the row (row only). rs_unseen / rs_unseen_ids: number of string-id columns
(all / the 4 main ids) whose raw value had < 5 rows on days STRICTLY BEFORE the row's day (gap fold 28 Oct: days 25-26;
test: days 25-28). Raw strings from data/*.parquet, not the full-train vocabulary codes. Writes train_x2rowst2(.g) + test_x2rowst2."""
import polars as pl, numpy as np, json, datetime as dt
meta = json.load(open("work/cache/meta.json")); strs = meta["strs"]; IDS = ["feature5", "feature18", "feature23", "feature24"]
tr = pl.read_parquet("data/train.parquet", columns=strs); te = pl.read_parquet("data/test.parquet", columns=strs)
d = pl.read_ipc("work/cache/train.feather", columns=["date"])["date"].to_numpy(); days = np.unique(d)
T = pl.read_ipc("work/cache/train.feather"); S = pl.read_ipc("work/cache/test.feather")
vec = {f"feature{v}_{j}" for v in [26,27,28,29,30,31,32,40,41,42,43,44,45,46] for j in range(32)}
num = [c for c in T.columns if c not in vec | {"watched", "date", "request_id", "id", "wday"} | set(strs)]
def nancnt(F, raw): return (np.isnan(F.select(num).to_numpy().astype(np.float32)).sum(1) + raw.select(pl.all().is_null().cast(pl.Int32)).sum_horizontal().to_numpy()).astype(np.float32)
def unseen(qraw, hist):           # hist: boolean mask of train rows forming the history
    a = np.zeros(len(qraw), np.float32); b = np.zeros(len(qraw), np.float32)
    for c in strs:
        vc = tr[c].filter(pl.Series(hist)).drop_nulls().value_counts().filter(pl.col("count") >= 5)[c]
        u = (~qraw[c].is_in(vc.implode()).fill_null(False)).to_numpy().astype(np.float32)   # null -> unseen too
        a += u; b += u if c in IDS else 0
    return a, b
n_tr = nancnt(T, tr); un = np.zeros(len(d), np.float32); ui = np.zeros(len(d), np.float32)
for D in days:
    m = d == D; a, b = unseen(tr.filter(pl.Series(m)), d < D); un[m], ui[m] = a, b
m28 = d == days[3]; g_un, g_ui = un.copy(), ui.copy(); a, b = unseen(tr.filter(pl.Series(m28)), d < days[2]); g_un[m28], g_ui[m28] = a, b
s_un, s_ui = unseen(te, np.ones(len(d), bool)); n_te = nancnt(S, te)
def w(base, cols, path): pl.concat([pl.read_ipc(f"work/cache/{base}.feather"), pl.DataFrame(cols)], how="horizontal").write_ipc(f"work/cache/{path}.feather")
w("train_x2", {"rs_nan": n_tr, "rs_unseen": un, "rs_unseen_ids": ui}, "train_x2rowst2")
w("train_x2g", {"rs_nan": n_tr, "rs_unseen": g_un, "rs_unseen_ids": g_ui}, "train_x2rowst2g")
w("test_x2", {"rs_nan": n_te, "rs_unseen": s_un, "rs_unseen_ids": s_ui}, "test_x2rowst2")
y = T["watched"].to_numpy()
for nm, a28, at in (("rs_nan", n_tr[m28], n_te), ("rs_unseen", un[m28], s_un), ("rs_unseen_ids", ui[m28], s_ui), ("gap rs_unseen_ids", g_ui[m28], s_ui)):
    print(f"{nm:18s} 28Oct mean {a28.mean():.2f} test mean {at.mean():.2f} | quantiles 28Oct {np.quantile(a28,[.1,.5,.9])} test {np.quantile(at,[.1,.5,.9])}")
print("unseen user share: 28Oct (hist 25-27)", float((tr['feature5'].filter(pl.Series(m28)).is_in(tr['feature5'].filter(pl.Series(d < days[3])).value_counts().filter(pl.col('count')>=5)['feature5'].implode())).not_().mean()))
