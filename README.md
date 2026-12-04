# ShareChat RecSys Challenge: watch prediction

Methods report, code and saved models for our entry in the ShareChat RecSys Challenge. The task is to predict the
probability that a user watches a video post; the metric is ROC-AUC.

**Start with the report: [`report/report.pdf`](report/report.pdf)** (also [`report.md`](report/report.md) and
[`report.html`](report/report.html)).

## What the report covers

| Part | Content | Headline |
|---|---|---|
| I. Row-only solution | Final file `candWHA`: seven members blended per row in log-odds. Every row is scored from that row alone. | Public AUC 0.83483 |
| II. Cross-row method | File `xrb5`, which also reads other rows of the scored file. The host's rule does not allow such features, so it is not a row-only solution. | Public AUC 0.88831 |
| III. Path to production | The row-only solution measured as a serving model: ranking inside a request, calibration, CPU cost, freshness, cold start, and use cases at ShareChat. | See the scorecard, Table 11 |

One point in Part I needs the host's ruling and is stated in the report (Section 6): three of the seven members, 30% of
the blend weight, are trained on soft targets from a teacher that sees cross-row features of the *training* file. Their
inference is row-only. The last submitted file trained on labels only is `candT` (public 0.83451).

## Layout

| Path | Content |
|---|---|
| [`report/`](report) | The report, its figures, the small data files it is built from, and the scripts that compute them |
| [`code/work/`](code/work) | Feature preparation and training scripts |
| [`code/loop/`](code/loop) | Fold runner, evaluation and blend builders (`blend_candWHA.py` builds the Part I file) |
| [`code/analysis/`](code/analysis) | Diagnostics quoted in the report |
| [`pipeline/`](pipeline) | The base pipeline with exact commands |
| [`models/`](models), [`ARTIFACTS.md`](ARTIFACTS.md) | Saved model files with sizes and checksums |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | Log of what was tried, with scores |
| `eb3.csv` | An early row-only prediction file from the withdrawn leaky-teacher family (report Section 6), kept from the first commit |

Competition data is not in this repository.

## Rebuilding the report

```bash
python report/metrics.py        # Part I validation numbers from the saved fold predictions
python report/production.py     # Part III: calibration, in-request ranking, cold start
python report/bench.py          # Part III: training-window test and CPU timings (needs a GPU)
~/venvs/ag/bin/python report/bench_ag.py    # Part III: CPU cost of the AutoGluon stack
python report/colsides.py       # Part III: request-level and candidate-level columns
python report/report.py         # figures, report.md, report.html, report.pdf
```

The first five need the competition data and the fold predictions on the training machine. The last one needs only the
files in `report/data/`.
