"""Build the methods report: tables and figures -> report.md -> report.html -> report.pdf.

    python report/report.py            (from the project root or from report/)

Inputs are the small files in report/data/: metrics.json (written by report/metrics.py from the fold predictions),
submissions.csv, experiments.csv, learning_curve.csv, request_size.csv. No competition data is needed here.
"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(OUT, "data")
M = json.load(open(os.path.join(D, "metrics.json"))); F = M["folds"]; W = M["weights"]
sub = pd.read_csv(os.path.join(D, "submissions.csv")).fillna("")
ex = pd.read_csv(os.path.join(D, "experiments.csv"))
lc = pd.read_csv(os.path.join(D, "learning_curve.csv"))
rs = pd.read_csv(os.path.join(D, "request_size.csv"), dtype={"rows_in_request": str})
xs = pd.read_csv(os.path.join(D, "crossrow_steps.csv")); xsub = pd.read_csv(os.path.join(D, "crossrow_submissions.csv"), dtype=str)
REPO = "https://github.com/Thebinary110/recsys-prediction-store"

FOLDS = ["27", "28", "gap"]; FLAB = {"27": "27 Oct", "28": "28 Oct", "gap": "gap fold"}
C = {"27": "#257de0", "28": "#f47230", "gap": "#00b894"}; MK = {"27": "o", "28": "s", "gap": "D"}
INK, MUTE, GRID = "#191919", "#666666", "#e3e3e3"
SHORT = {"t15": "XGBoost (tuned)", "n3": "MLP", "dx3": "Distilled XGBoost", "dx5": "Distilled XGBoost d10", "dn3": "Distilled MLP",
         "hgb": "HistGBM", "ag": "AutoGluon stack"}
ORDER = ["t15", "hgb", "ag", "n3", "dx3", "dx5", "dn3"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11.5, "axes.edgecolor": MUTE, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTE, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})


def clean(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=160, facecolor="white"); plt.close(fig)


# ---------------------------------------------------------------- figures
def fig_progress():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]}, constrained_layout=True)
    s = sub[sub.file != "lgb3"].reset_index(drop=True); x = np.arange(len(s))
    a.plot(x, s.public, color=MUTE, lw=1.2, zorder=1)
    for lab, kw, txt in (("hard", dict(marker="o", fc=INK, ec=INK), "hard labels only"),
                         ("mixed", dict(marker="o", fc="white", ec=INK, lw=1.8), "includes distilled members"),
                         ("invalid", dict(marker="X", fc=MUTE, ec=MUTE), "leaky validation (withdrawn)")):
        k = s.labels == lab
        a.scatter(x[k], s.public[k], s=70, zorder=3, label=txt, **{("facecolor" if n == "fc" else "edgecolor" if n == "ec" else "linewidth" if n == "lw" else n): v for n, v in kw.items()})
    for i in (0, 1, 4, len(s) - 1):
        a.annotate(f"{s.public[i]:.5f}", (x[i], s.public[i]), textcoords="offset points",
                   xytext=(0, 9 if i != 1 else -16), ha="center", fontsize=10)
    a.set_xticks(x); a.set_xticklabels(s.file, rotation=40, ha="right", fontsize=9.5)
    a.set_ylabel("Public leaderboard AUC"); a.set_title("Public score of each submitted file"); a.set_ylim(0.8332, 0.8350)
    a.legend(loc="lower right", fontsize=9.5); clean(a)
    keys = ["bl1", "candA", "candT", "candTB", "candTB_novec", "candW", "candWH", "candWHA"]; xb = np.arange(len(keys))
    for f in FOLDS:
        y = [F[f]["blend"][k] for k in keys]
        b.plot(xb, y, color=C[f], marker=MK[f], ms=6.5, lw=2, label=FLAB[f])
        b.annotate(FLAB[f], (xb[-1], y[-1]), textcoords="offset points", xytext=(8, -3), fontsize=10)
    b.set_xticks(xb); b.set_xticklabels(keys, rotation=40, ha="right", fontsize=9.5); b.set_xlim(-0.3, len(keys) + 0.6)
    b.set_ylabel("Validation AUC"); b.set_title("Same blends on the three validation folds"); b.legend(loc="lower right", fontsize=9.5); clean(b)
    save(fig, "fig_progress.png")


def fig_members():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]}, constrained_layout=True)
    rows = ORDER + ["blend"]; yy = np.arange(len(rows))[::-1]
    for f in FOLDS:
        v = [F[f]["member"][k]["bag"] for k in ORDER] + [F[f]["blend"]["candWHA"]]
        a.scatter(v, yy, color=C[f], marker=MK[f], s=62, zorder=3, label=FLAB[f], edgecolor="white", linewidth=1)
    a.set_yticks(yy); a.set_yticklabels([SHORT[k] for k in ORDER] + ["Final blend"]); a.axhline(0.5, color=MUTE, lw=0.8)
    a.set_xlabel("Validation AUC (seed bag)"); a.set_title("Each member and the blend, by fold"); a.legend(loc="upper left", fontsize=9.5)
    clean(a, "x"); a.grid(axis="y", color=GRID, lw=0.8)
    yb = np.arange(len(ORDER))[::-1]; w = [W[k] for k in ORDER]; dist = [k.startswith("d") for k in ORDER]
    b.barh(yb, w, height=0.55, color=[("white" if d else INK) for d in dist], edgecolor=INK, hatch=None, linewidth=1.3)
    for y, x_, d in zip(yb, w, dist):
        if d: b.barh(y, x_, height=0.55, color="none", edgecolor=INK, hatch="////", linewidth=0)
        b.text(x_ + 0.006, y, f"{x_:.2f}", va="center", fontsize=10.5)
    b.set_yticks(yb); b.set_yticklabels([SHORT[k] for k in ORDER]); b.set_xlim(0, 0.31); b.set_xlabel("Blend weight")
    b.set_title("Weights (hatched = distilled)"); clean(b, "x")
    save(fig, "fig_members.png")


def fig_contrib():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1, 1.25]}, constrained_layout=True)
    idx = [F["28"]["corr_order"].index(k) for k in ORDER]; cm = np.array(F["28"]["corr"])[np.ix_(idx, idx)]
    im = a.imshow(cm, cmap="Blues", vmin=0.96, vmax=1.0)
    for i in range(len(ORDER)):
        for j in range(len(ORDER)):
            a.text(j, i, "1" if i == j else f"{cm[i, j]:.3f}"[1:], ha="center", va="center", fontsize=9.5, color="white" if cm[i, j] > 0.988 else INK)
    lab = [SHORT[k].replace("Distilled", "Dist.").replace(" stack", "") for k in ORDER]
    a.set_xticks(range(len(ORDER))); a.set_xticklabels(lab, rotation=40, ha="right", fontsize=9.5); a.set_yticks(range(len(ORDER))); a.set_yticklabels(lab, fontsize=9.5)
    a.set_title("Rank correlation between members (28 Oct)"); a.tick_params(length=0)
    for s_ in a.spines.values(): s_.set_visible(False)
    yb = np.arange(len(ORDER))[::-1]
    for off, f in ((0.24, "27"), (0.0, "28"), (-0.24, "gap")):
        d = np.array([F[f]["loo"][k] for k in ORDER]) * 1e4
        b.errorbar(d[:, 0], yb + off, xerr=[d[:, 0] - d[:, 1], d[:, 2] - d[:, 0]], fmt=MK[f], color=C[f], ms=6, lw=1.6, capsize=0, label=FLAB[f])
    b.axvline(0, color=INK, lw=1); b.set_yticks(yb); b.set_yticklabels([SHORT[k] for k in ORDER])
    b.set_xlabel("AUC lost without the member (x 0.0001)"); b.set_title("Leave-one-member-out, 95% interval")
    b.set_ylim(-1.3, len(ORDER) - 0.4); b.legend(loc="lower center", fontsize=9.5, ncol=3)
    clean(b, "x")
    save(fig, "fig_contrib.png")


def fig_experiments():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1]}, constrained_layout=True)
    for ax, panel, title in ((a, "blend", "Inside the blend of the time"), (b, "single", "Other ideas, own reference")):
        e = ex[ex.panel == panel].reset_index(drop=True); y = np.arange(len(e))[::-1]
        for kept, fc, lab in ((True, INK, "kept"), (False, "white", "rejected")):
            k = (e.verdict == "kept") == kept
            if k.any():
                ax.errorbar(e.d28[k] * 1e4, y[k], xerr=[(e.d28[k] - e.lo28[k]) * 1e4, (e.hi28[k] - e.d28[k]) * 1e4], fmt="o", ms=7, mfc=fc, mec=INK,
                            ecolor=INK, lw=1.5, mew=1.5, label=lab)
        ax.axvline(0, color=INK, lw=1); ax.set_yticks(y); ax.set_yticklabels(e.name, fontsize=9.8); ax.set_title(title)
        ax.set_xlabel("AUC change, 28 Oct (x 0.0001)"); clean(ax, "x")
    a.legend(loc="lower right", fontsize=9.5)
    save(fig, "fig_experiments.png")


def fig_limits():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.0), constrained_layout=True)
    sty = {"base (raw+sim+te)": ("All row features", INK, "-", "o"), "raw only": ("Raw columns only", MUTE, "--", "s"),
           "raw+sim (no te)": ("Raw + vector similarities", "#257de0", ":", "D")}
    for k, (lab, col, ls, mk) in sty.items():
        d = lc[lc.features == k].sort_values("train_rows")
        a.plot(d.train_rows / 1e3, d.auc, color=col, ls=ls, marker=mk, ms=6, lw=2, label=lab)
    a.set_xscale("log"); a.set_xticks([57, 117, 235, 470, 939]); a.set_xticklabels(["57k", "117k", "235k", "470k", "939k"]); a.minorticks_off()
    a.set_xlabel("Training rows"); a.set_ylabel("Validation AUC (28 Oct)"); a.set_title("More rows still help"); a.legend(loc="lower right", fontsize=9.5); clean(a)
    x = np.arange(len(rs)); b.bar(x, rs.watch_rate * 100, width=0.6, color=INK)
    for i, v in enumerate(rs.watch_rate * 100): b.text(i, v + 0.3, f"{v:.2f}%" if v < 1 else f"{v:.1f}%", ha="center", fontsize=10.5)
    b.set_xticks(x); b.set_xticklabels(rs.rows_in_request); b.set_xlabel("Rows in the request (not visible to a row-only model)")
    b.set_ylabel("Watch rate (%)"); b.set_title("Watch rate falls with request size"); b.set_ylim(0, 17); clean(b)
    save(fig, "fig_limits.png")


def fig_crossrow():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.45, 1]}, constrained_layout=True)
    y = np.arange(len(xs))[::-1]
    a.hlines(y, 0.835, xs.auc28, color=GRID, lw=1.2, zorder=1); a.scatter(xs.auc28, y, s=62, color=INK, zorder=3)
    for yy_, v in zip(y, xs.auc28): a.text(v + 0.0016, yy_, f"{v:.5f}", va="center", ha="left", fontsize=10.5)
    a.set_yticks(y); a.set_yticklabels(xs.step, fontsize=10); a.set_xlim(0.835, 0.902); a.set_xlabel("Validation AUC, 28 Oct (single XGBoost)")
    a.set_title("Each feature group added in turn"); clean(a, "x")
    x = np.arange(len(xsub)); pv = xsub.public.astype(float)
    b.plot(x, pv, color=INK, marker="o", ms=7, lw=1.6)
    for i, v in enumerate(pv): b.annotate(f"{v:.5f}", (i, v), textcoords="offset points", xytext=[(8, -4), (8, -4), (8, -4), (-6, 7), (0, -16), (0, 8)][i], ha=["left", "left", "left", "right", "center", "center"][i], fontsize=10)
    b.set_xticks(x); b.set_xticklabels(xsub.file); b.set_ylabel("Public leaderboard AUC"); b.set_title("Public score by file")
    b.set_ylim(0.8838, 0.8890); b.set_xlim(-0.4, len(x) - 0.4); clean(b)
    save(fig, "fig_crossrow.png")


# ---------------------------------------------------------------- tables
def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


a5 = lambda v: f"{v:.5f}"; d5 = lambda v: f"{v:+.5f}"
ci = lambda t: f"{t[0] * 1e4:+.1f} [{t[1] * 1e4:+.1f}, {t[2] * 1e4:+.1f}]"
bl = lambda k: [a5(F[f]["blend"][k]) for f in FOLDS]
pub = dict(zip(sub.file, sub.public))


def build_md():
    fin = "candWHA"
    t_sum = table(["File", "Training targets", "27 Oct", "28 Oct", "Gap fold", "Public"],
                  [["`candWHA` (final)", "labels + teacher targets"] + bl("candWHA") + [f"**{pub['candWHA']:.5f}**"],
                   ["`candT`", "labels only"] + bl("candT") + [a5(pub["candT"])],
                   ["`bl1` (first blend)", "labels only"] + bl("bl1") + [a5(pub["bl1"])]])
    t_fold = table(["Fold", "Training days", "Training rows", "Validation day", "Rows scored", "Watch rate", "Rows with an unseen post"],
                   [[FLAB[f], {"27": "25-26 Oct", "28": "25-27 Oct", "gap": "25-26 Oct"}[f], f"{F[f]['train_rows']:,}", F[f]["day"][5:].replace("10-", "") + " Oct",
                     f"{F[f]['rows_scored']:,}", f"{F[f]['watch_rate']:.2%}", f"{F[f]['unseen_post_share']:.1%}"] for f in FOLDS])
    cfg = {"t15": "depth 8, learning rate 0.03, min child weight 200, column sample 0.4, L2 20, L1 2",
           "hgb": "255 leaves, min leaf 200, L2 20, feature sample 0.4, early stop on 10% of training rows",
           "ag": "5 request-grouped bag folds; LightGBM, LightGBM-XT, CatBoost, XGBoost, ExtraTrees on two levels",
           "n3": "quantile-normal inputs, embeddings for low-cardinality ids, 1024-1024-512 trunk, dropout 0.3",
           "dx3": "depth 8, learning rate 0.03, min child weight 50", "dx5": "depth 10, learning rate 0.02, column sample 0.2",
           "dn3": "same network as the MLP"}
    t_mem = table(["Member", "Targets", "Seeds", "Weight", "27 Oct", "28 Oct", "Gap fold"],
                  [[SHORT[k], "0.75 teacher + 0.25 label" if k.startswith("d") else "labels", F["28"]["member"][k]["seeds"], f"{W[k]:.2f}"]
                   + [a5(F[f]["member"][k]["bag"]) for f in FOLDS] for k in ORDER]
                  + [["**Blend**", "", "", "1.00"] + [f"**{x}**" for x in bl(fin)]])
    t_cfg = "\n".join(f"- **{SHORT[k]}:** {cfg[k]}." for k in ORDER)
    prev = None; rows = []
    for _, r in sub.iterrows():
        v = bl(r.blend_key) if r.blend_key else ["-"] * 3
        if r.blend_key and r.blend_key == prev: v = ["same"] * 3
        prev = r.blend_key or prev
        rows.append([f"`{r.file}`", r.change, {"hard": "labels", "mixed": "mixed", "invalid": "leaky"}[r.labels]] + v + [a5(r.public)])
    t_prog = table(["File", "Change", "Targets", "27 Oct", "28 Oct", "Gap fold", "Public"], rows)
    steps = [("candA|bl1", "Seed bags (bl1 to candA)"), ("candT|candA", "Tuned XGBoost (candA to candT)"), ("candTB|candT", "Distilled half added (candT to candTB)"),
             ("candTB_novec|candTB", "Raw vector dimensions dropped"), ("candW|candTB_novec", "Weights fitted on 27 Oct"),
             ("candWH|candW", "HistGBM added"), ("candWHA|candWH", "AutoGluon stack added"), ("candWHA|bl1", "**Total, bl1 to candWHA**")]
    t_step = table(["Step", "27 Oct", "28 Oct", "Gap fold"], [[lab] + [ci(F[f]["vs"][k]) for f in FOLDS] for k, lab in steps])
    t_dist = table(["Comparison", "27 Oct", "28 Oct", "Gap fold"],
                   [["Final blend minus hard-label blend"] + [ci(F[f]["vs"]["candWHA|hard_only"]) for f in FOLDS],
                    ["Hard-label blend minus `candT`"] + [ci(F[f]["vs"]["hard_only|candT"]) for f in FOLDS]])
    t_seg = table(["Blend", "Seen post, 28 Oct", "Unseen post, 28 Oct", "Seen post, gap", "Unseen post, gap", "Lockbox, 28 Oct", "Lockbox, gap"],
                  [[f"`{k}`", a5(F["28"]["blend_seen"][k]), a5(F["28"]["blend_unseen"][k]), a5(F["gap"]["blend_seen"][k]), a5(F["gap"]["blend_unseen"][k]),
                    a5(F["28"]["lockbox"][k]), a5(F["gap"]["lockbox"][k])] for k in ("bl1", "candT", "candWHA")])
    t_rej = table(["Idea", "Result"], [
        ["Recency weighting (three half-lives; last 48 h only)", "none beats uniform weights on both folds"],
        ["Cohort watch rates (k-means) + 356 vector interactions", "-0.00057 / +0.00003"],
        ["Collaborative-filtering embeddings (post, creator)", "0.00000 / -0.00013"],
        ["Cold-creator specialist model", "0.0000 to -0.0011 across mixing weights"],
        ["Chronos-2 forecast of each post's hourly watch rate", "0.83879 against 0.83883"],
        ["TabM, TabR, feature-token Transformer as members", "at most +0.00007 in the blend"],
        ["Two-tower network, hard and distilled", "fitted weight 0"],
        ["CatBoost member without raw ids", "+0.00004 mean over folds (below the bar)"],
        ["CatBoost member with raw ids as categories", "-0.00010 to -0.00018"],
        ["Pairwise ranking objective for trees", "0.0006-0.0013 below log-loss"],
        ["Regression on teacher log-odds", "-0.0005 to -0.0010"],
        ["Hiding post history on 10% or 25% of training rows", "0.00000 on all folds"],
        ["PCA of vectors, top-300 selection, leaf-wise trees, class weight", "-0.00003 to +0.00003"],
        ["Dropping the 15 / 30 / 60 most drifting columns", "within seed noise"],
        ["Training weights from a train-vs-test classifier", "-0.0004 to -0.0015"],
        ["Network with a within-request listwise loss", "-0.005 from the listwise term"],
    ])
    xm = [("XGBoost, screened lags (3-seed bag)", .7 * .601, "0.89110", "0.89205"), ("XGBoost, post-counter changes", .7 * .183, "0.88949", "0.89055"),
          ("XGBoost, within-request shares of a first-stage score", .7 * .037, "-", "0.88818"), ("Request re-rankers (mean of 3)", .7 * .179, "-", "0.88574"),
          ("ExcelFormer, 256 columns", .3, "0.88947", "0.89036")]
    t_xmem = table(["Member", "Share of blend", "27 Oct", "28 Oct"], [[n, f"{w:.3f}", v27, v28] for n, w, v27, v28 in xm] + [["**Blend**", "1.000", "**0.89171**", "**0.89185**"]])
    t_xsub = table(["File", "Content", "Validation", "Public"], [[f"`{r.file}`", r.content, r.validation, r.public] for _, r in xsub.iterrows()])
    md = f"""# Watch prediction for the ShareChat RecSys Challenge: row-only and cross-row methods

*Part I documents the row-only solution (`candWHA`): every row is scored from that row alone. Part II documents the cross-row method (`xrb5`), which also reads other rows of the scored file. Every score is ROC-AUC. Part I validation numbers were recomputed for this report from the saved fold predictions (`report/metrics.py`); Part II numbers are those recorded when each run was made; public scores are those returned for our own submissions.*

<h2 style="font-size:12.5pt; border-bottom:1pt solid #333; padding-bottom:2pt">Part I. Row-only solution</h2>

## 1. Summary

The final row-only file, `candWHA`, scores **{pub['candWHA']:.5f}** on the public leaderboard, against {pub['bl1']:.5f} for the first row-only blend. It is a weighted mean, in log-odds and per row, of seven members: a tuned XGBoost, a HistGBM, an AutoGluon stack, an MLP and three distilled students. Every member reads the features of one row plus lookup tables learned from training labels; none reads another row of the scored file. On validation the final blend is {F['28']['vs']['candWHA|bl1'][0]:+.5f} to {F['27']['vs']['candWHA|bl1'][0]:+.5f} above the first blend, with request-level bootstrap intervals clear of zero on all three folds.

One point needs the host's ruling. Three members ({sum(W[k] for k in W if k.startswith('d')):.0%} of the weight) are trained on soft targets from a teacher that sees cross-row features of the *training* file. Their inference is row-only, but training-time targets of this kind were never ruled on. The last submitted file with labels only is `candT` ({pub['candT']:.5f}). Removing the distilled members from the final blend costs {F['gap']['vs']['candWHA|hard_only'][0]:.5f} to {F['28']['vs']['candWHA|hard_only'][0]:.5f} on validation (Table 4).

**Table 1. The three reference files: validation AUC by fold and public score.**

{t_sum}

## 2. Task, data and the row-independence rule

The task is to predict the probability that a user watches a video post. Training data are 1,537,638 rows from 25 Oct 18:00 to 28 Oct 18:00; the test file has 1,037,090 rows from 28 to 31 Oct. There are 624 masked columns, including 14 vectors of 32 dimensions (7 on the user side, 7 on the post side), and about 5% of rows are watched. The public leaderboard uses 40% of the test rows.

The host scores every row independently when reproducing a solution. Its clarifications in the competition forum set the line used here: features derived from `request_id` (rows per request, aggregates or ranks within a request) are not allowed; user and item statistics computed from training data only are allowed, including out-of-fold statistics within train. We read this as: nothing may be counted across rows of the scored file.

## 3. Validation protocol

Folds follow time, because the test period starts where training ends. The gap fold skips a day to imitate the distance between training and the later test days.

**Table 2. Validation folds.** *For the 28 Oct and gap folds, 20% of requests form a lockbox that is left out of every comparison.*

{t_fold}

Until 16 Nov a change was judged on the two day-folds. From 17 Nov it was screened on one seed and kept only if a three-seed run raised the blend on every fold, with the lower end of a 95% interval above zero; the two exceptions are named in Section 7. Intervals come from a paired bootstrap that resamples whole requests ({M['bootstrap']} resamples in this report). The unseen-post segment must not get worse. An accepted change was then scored once on the lockbox. A single-model gain above 0.002 triggered a leak audit before any verdict. On a 30-50% public share, the difference between two similar blends has a standard deviation of about 0.00004-0.00006, so public steps below 0.0001 are not evidence by themselves.

## 4. Features

All features are functions of one row, or of that row's ids looked up in tables built from training labels.

- **Row table.** Numeric columns as float32; each vector expanded to 32 columns; string ids mapped to integer codes with the vocabulary taken from train; the timestamp split into hour, minute of day and weekday. 603 raw columns enter the models.
- **Vector similarities.** Norms of the 14 vectors plus dot product and cosine for all 91 pairs: 196 columns. These carry about 27% of the tree model's gain and are worth +0.007 to +0.008 AUC at every training size (Figure 5).
- **Training-only lookups.** Smoothed target encodings (prior 30) and log history counts for 12 id columns: 24 columns. A training row on day d uses labels from days before d only; test rows use all training days. They carry under 1% of model gain.
- **Dropped.** The user id code (a frequency rank, unseen for 93% of test rows), raw post and creator ids, and, in the tree members of the final blend, the 448 raw vector dimensions: with the similarities present they only diluted column sampling.

## 5. Models and blend

**Table 3. Members of the final blend: seed-bag validation AUC by fold.** *XGBoost members stop early on the validation day and are refitted on all four days for 1.15 times the best round count.*

{t_mem}

Settings:

{t_cfg}

<img src="fig_members.png" alt="Member AUC by fold and blend weights">

*Figure 1. Left: validation AUC of each member's seed bag and of the final blend on the three folds. Right: blend weights; hatched bars are the distilled students.*

The blend converts each member's probability to log-odds, averages over seeds, takes the weighted mean and maps back with a sigmoid. No rank or normalisation over the test file is used, so a row's score does not change when other rows are added or removed; the build script checks this by rescoring a shuffled subset. Against rank averaging the log-odds blend differs by +0.00001 (28 Oct) and +0.00003 (gap fold). Weights were fitted on 27 Oct by a coordinate search on a 0.05 grid and checked on the other two folds, so 27 Oct blend numbers from `candW` onwards are in-sample for the weights.

## 6. Training-time distillation: an open question for the host

The three distilled members copy a teacher: an XGBoost model on the row features plus label-free cross-row features of the training file (request size, user timelines, post counters). Teacher targets are forward-chained: the target for a row of day D in user group k comes from a model fitted on days before D and on the other user groups of day D. A student is trained on 0.75 x teacher probability + 0.25 x label and uses row features only, in training and at inference. No cross-row quantity is computed on the test file.

An earlier version built teacher folds over all days including the validation day. Its validation scores were inflated (0.841) and its public score fell below `bl1` (`eb4`, {pub['eb4']:.5f}); those numbers were withdrawn and the teacher rebuilt as described above.

**Table 4. What distillation adds to the final blend: AUC difference in units of 0.0001, with 95% interval.** *"Hard-label blend" keeps the four non-distilled members at their final weights, rescaled to sum to one.*

{t_dist}

The host has not said whether cross-row information used only to build training targets is within the rule. If it is not, the fallback is `candT` as submitted, or a rebuild of the final blend without the three students.

## 7. Results

**Table 5. Row-only submissions in order, 13 to 22 Nov.** *Targets: labels = hard labels only; mixed = some members trained on teacher targets. Validation columns show the corresponding blend on non-lockbox rows; "same" = validation blend unchanged from the row above.*

{t_prog}

<img src="fig_progress.png" alt="Public score by submission and validation AUC by fold">

*Figure 2. Left: public score of each submitted file (filled: labels only; open: includes distilled members; cross: the withdrawn leaky-teacher file). Right: validation AUC of the same sequence of blends on the three folds.*

**Table 6. Gain of each step: AUC difference in units of 0.0001, with 95% interval from the request-level bootstrap.**

{t_step}

The tuned XGBoost did not move the blend on validation: its single-model gain of +0.0001 to +0.0003 was within seed spread. It stayed because the later steps were measured on top of it. HistGBM clears zero on 27 Oct and the gap fold and touches zero on 28 Oct. The AutoGluon stack touches zero on both forward folds here; it had cleared them when measured against `candW`. Both were built on that near-miss evidence. The public score moved the same way (+0.00006 and +0.00009), which is within public-split noise.

**Table 7. Segments and lockbox for the three reference blends.**

{t_seg}

## 8. What each member contributes

<img src="fig_contrib.png" alt="Member rank correlations and leave-one-out losses">

*Figure 3. Left: Spearman correlation between member seed bags on 28 Oct. Right: AUC lost when one member is removed and the remaining weights are rescaled (95% interval).*

The members agree closely (rank correlation 0.97-0.999), which is why each new member adds little. HistGBM and the AutoGluon stack give the largest leave-one-out losses, around 0.0001. The depth-10 distilled XGBoost is almost a copy of the depth-8 one (0.999) and contributes nothing measurable at its 0.05 weight.

## 9. Experiments that did not hold

<img src="fig_experiments.png" alt="Kept and rejected experiments with intervals">

*Figure 4. AUC change on the 28 Oct fold with 95% interval, as recorded when each decision was made. Left: changes measured inside the blend of the time. Right: feature and model ideas measured against a single XGBoost or the blend. Filled points were kept.*

**Table 8. Other rejected ideas: AUC change (27 Oct / 28 Oct where two numbers are given).**

{t_rej}

Leaks found and removed along the way, each caught by a validation gain too large to be real or by a public score that did not follow:

- The user id code is a frequency rank, i.e. a rows-per-user count: validation 0.86658, public 0.81225. Removed from every model.
- A count of unseen-id codes used a vocabulary built over all training days and acted as a proxy for request size on the validation day (+0.024 single model). Rejected; the leak-free version adds 0.00000.
- Leave-one-group-out target encodings let trees decode the row's own label (validation 0.77, best round 0). Replaced by 5-fold out-of-fold statistics, which then added nothing.
- Teacher folds that included the validation day (Section 6).

## 10. What limits a row-only score

<img src="fig_limits.png" alt="Learning curve and watch rate by request size">

*Figure 5. Left: validation AUC against training rows for three feature sets (tuned XGBoost, 28 Oct). Right: watch rate by the number of rows in the request on 28 Oct.*

A request carries roughly the same number of watches whatever its size, so the watch rate of a row falls from 14.8% in single-row requests to 0.13% in requests of 20-49 rows. Request size is a cross-row count and is not available to a row-only model. A pairwise error analysis on 28 Oct shows the consequence: the row-only blend orders {1 - 0.1598:.1%} of watched/unwatched pairs correctly; 63% of its wrong pairs put a watched row from a smaller request below an unwatched row from a larger one; 40% of its wrong pairs are fixed by request size alone; and 43% are wrong for every model we have, cross-row ones included. Estimating request size from the row's own features reaches R2 0.32 and adds nothing, because the trees already use that part. The search for a recoverable row-only error block found none.

The learning curve is still rising at the full training size (+0.0018 for the last doubling), so the remaining row-only gains would come from more training rows rather than new features.

<h2 style="font-size:12.5pt; border-bottom:1pt solid #333; padding-bottom:2pt">Part II. Cross-row method</h2>

## 11. What changes

Part II adds features computed across rows of the same file: the training file for training rows and the test file for test rows. They use `request_id` and counts over the rows being scored. The host's rule (Section 2) does not allow such features, so `xrb5` is not a row-only solution; it is documented here as the method behind the higher public score ({xsub.public.iloc[-1]}). Everything from Part I stays: the row table, the similarities and the training-only lookups.

## 12. Features

Each group was added to one XGBoost model (same settings as the base model of Part I) and kept when the 28 Oct validation AUC rose.

- **Request and user counts.** Rows per request, rows per user, requests per user, distinct posts and creators per request and per user, how often the post and the creator appear in the file, and the rank and mean of numeric columns within the request.
- **User timeline.** Time gaps to the user's previous and next request, values of neighbouring requests, deviations of a row from the user's and the request's means.
- **Counter changes.** Change of each user-side counter column between that user's consecutive requests; change of each post-side counter column between consecutive appearances of the same post.
- **Screened lags.** For the 90 post-counter columns that passed a screen on training days: values 1, 2, 5 and 10 appearances back and ahead, and rates of change.

Three counts alone (rows per request, rows per user, requests per user) lift a LightGBM from 0.83604 to 0.88442. That is most of the distance between the two parts; the later groups add about 0.003 on top of the first one (Figure 6).

<img src="fig_crossrow.png" alt="Validation AUC by feature group and public score by submission">

*Figure 6. Left: 28 Oct validation AUC of a single XGBoost as each cross-row feature group is added. Right: public score of each submitted cross-row file.*

## 13. Models and blend

**Table 9. Members of `xrb5`: share of the blend and validation AUC as recorded.** *The blend is a weighted mean of ranks over the scored file.*

{t_xmem}

The re-ranker is a row MLP followed by two attention layers across the rows of one request, so each row's score depends on the other rows of its request. ExcelFormer is a tabular Transformer trained on the 256 highest-ranked columns for 6 epochs. Blend weights inside the tree and re-ranker part were set on 28 Oct; the 70:30 split with ExcelFormer was fixed before its second-fold check.

## 14. Results

**Table 10. Cross-row submissions in order.** *Validation is the 28 Oct AUC, or the gain over the previous file where the comparison was made on non-lockbox rows.*

{t_xsub}

Adding ExcelFormer raised the blend by +0.00043 [+0.00031, +0.00056] on 27 Oct and +0.00036 [+0.00024, +0.00049] on 28 Oct. The 3-seed bag in the main slot added +0.00011 [+0.00004, +0.00018] and +0.00015 [+0.00007, +0.00022], and +0.00015 [+0.00001, +0.00028] on the lockbox. Rejected on the same rule as Part I: tuned XGBoost settings, dropping raw vector dimensions, a seed bag in the second slot, refitted blend weights, a HistGBM member, an AutoGluon member, time-window counts, self-training on validation-day rows, listwise losses for the re-ranker, and averaging eight re-rankers.

Two caveats on the validation numbers. The 90 screened columns were chosen with labels of days before 28 Oct, which include 27 Oct, so the 27 Oct fold is slightly optimistic for the main model. The member with within-request shares of a first-stage score (2.6% of the blend) was built with folds over all days and carries the same leak family as the withdrawn teacher of Section 6.

## 15. What the difference between the two parts consists of

Section 10 showed that request size is the main thing a row cannot see. Three direct checks size it:

- One count added to the row-only XGBoost (rows in the request) gives 0.88673 / 0.88826 on validation and {a5(0.88397)} on the public board, against {a5(0.83883)} without it on 28 Oct.
- One bit added to `candWHA` ("the request has 20 or more rows", true for 1.3% of rows, applied as a fixed log-odds shift learned on train) gives {a5(0.83568)} public, +0.00085 over `candWHA`.
- An oracle that knows only log(request size) reaches 0.755 AUC alone; added as a shift to the row model it reaches 0.878.

So the 0.053 between `candWHA` and `xrb5` on the public board is information about the other rows of the request and the user's timeline, not a better model of the row. Within Part I, the levers we tested (Sections 7 to 10) were worth at most a few 0.0001 each and the last ones measured zero; we found no row-only change that closes any visible part of that distance. This is the evidence we have, not a proof that a higher row-only score cannot exist.

## 16. Code and artifacts

Repository: [{REPO}]({REPO})

- **Full code used to generate the submissions:** [`code/`]({REPO}/tree/main/code). `code/work/` holds feature preparation and training (`prep*.py`, `train_*.py`, `teacher_fc.py`), `code/loop/` the fold runner, evaluation and blend builders (`blend_candWHA.py` builds the Part I file; `xr/blend_xrb5.py` the Part II file), `code/analysis/` the diagnostics quoted in Sections 10 and 15. The base pipeline with exact commands is in [`pipeline/`]({REPO}/tree/main/pipeline).
- **Trained model artifacts:** [`models/`]({REPO}/tree/main/models), listed in [`ARTIFACTS.md`]({REPO}/blob/main/ARTIFACTS.md) with sizes and checksums. Saved model files exist for the LightGBM members and the ExcelFormer network. The XGBoost, HistGBM, MLP and re-ranker scripts wrote fold and test predictions but not model files; those members are reproduced by refitting from the scripts with the seeds and round counts in the run logs.
- **This report:** [`report/`]({REPO}/tree/main/report). `report/metrics.py` recomputes the Part I validation numbers from the saved fold predictions; `report/report.py` builds the figures, `report.md`, `report.html` and `report.pdf` from the files in `report/data/` alone.
"""
    return md


def render(md, out):
    import markdown
    html_body = markdown.markdown(md, extensions=["tables"])
    css = """
    @page { size: A4; margin: 14mm 15mm; }
    body { font-family: 'DejaVu Serif', Georgia, serif; font-size: 9.2pt; line-height: 1.32; color: #111; }
    h1 { font-size: 14pt; margin: 0 0 6pt 0; } h2 { font-size: 11pt; margin: 9pt 0 4pt 0; }
    p { margin: 3pt 0; text-align: justify; }
    table { border-collapse: collapse; margin: 4pt 0 6pt 0; font-size: 8.2pt; width: 100%; page-break-inside: avoid; }
    tr { page-break-inside: avoid; }
    th, td { border-bottom: 0.5pt solid #999; padding: 1.5pt 4pt; text-align: right; white-space: nowrap; }
    th:first-child, td:first-child { text-align: left; }
    th { border-bottom: 1pt solid #333; white-space: normal; vertical-align: bottom; }
    img { width: 100%; margin: 2pt 0 0 0; display: block; page-break-inside: avoid; }
    h2 { page-break-after: avoid; }
    em { font-size: 8.4pt; }
    li { margin: 1pt 0; }
    code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8pt; }
    td.w, th.w { white-space: normal; text-align: left; }
    """
    html = f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{html_body}</body></html>"
    open(os.path.join(out, "report.html"), "w").write(html)
    import weasyprint
    weasyprint.HTML(string=html, base_url=out).write_pdf(os.path.join(out, "report.pdf"))


if __name__ == "__main__":
    fig_members(); fig_progress(); fig_contrib(); fig_experiments(); fig_limits(); fig_crossrow()
    md = build_md(); open(os.path.join(OUT, "report.md"), "w").write(md)
    render(md, OUT); print("written", OUT)
