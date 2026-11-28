# Watch prediction for the ShareChat RecSys Challenge: row-only and cross-row methods

*Part I documents the row-only solution (`candWHA`): every row is scored from that row alone. Part II documents the cross-row method (`xrb5`), which also reads other rows of the scored file. Every score is ROC-AUC. Part I validation numbers were recomputed for this report from the saved fold predictions (`report/metrics.py`); Part II numbers are those recorded when each run was made; public scores are those returned for our own submissions.*

<h2 style="font-size:12.5pt; border-bottom:1pt solid #333; padding-bottom:2pt">Part I. Row-only solution</h2>

## 1. Summary

The final row-only file, `candWHA`, scores **0.83483** on the public leaderboard, against 0.83417 for the first row-only blend. It is a weighted mean, in log-odds and per row, of seven members: a tuned XGBoost, a HistGBM, an AutoGluon stack, an MLP and three distilled students. Every member reads the features of one row plus lookup tables learned from training labels; none reads another row of the scored file. On validation the final blend is +0.00082 to +0.00103 above the first blend, with request-level bootstrap intervals clear of zero on all three folds.

One point needs the host's ruling. Three members (30% of the weight) are trained on soft targets from a teacher that sees cross-row features of the *training* file. Their inference is row-only, but training-time targets of this kind were never ruled on. The last submitted file with labels only is `candT` (0.83451). Removing the distilled members from the final blend costs 0.00012 to 0.00023 on validation (Table 4).

**Table 1. The three reference files: validation AUC by fold and public score.**

| File | Training targets | 27 Oct | 28 Oct | Gap fold | Public |
|---|---|---|---|---|---|
| `candWHA` (final) | labels + teacher targets | 0.83790 | 0.84017 | 0.83910 | **0.83483** |
| `candT` | labels only | 0.83706 | 0.83949 | 0.83839 | 0.83451 |
| `bl1` (first blend) | labels only | 0.83688 | 0.83934 | 0.83807 | 0.83417 |

## 2. Task, data and the row-independence rule

The task is to predict the probability that a user watches a video post. Training data are 1,537,638 rows from 25 Oct 18:00 to 28 Oct 18:00; the test file has 1,037,090 rows from 28 to 31 Oct. There are 624 masked columns, including 14 vectors of 32 dimensions (7 on the user side, 7 on the post side), and about 5% of rows are watched. The public leaderboard uses 40% of the test rows.

The host scores every row independently when reproducing a solution. Its clarifications in the competition forum set the line used here: features derived from `request_id` (rows per request, aggregates or ranks within a request) are not allowed; user and item statistics computed from training data only are allowed, including out-of-fold statistics within train. We read this as: nothing may be counted across rows of the scored file.

## 3. Validation protocol

Folds follow time, because the test period starts where training ends. The gap fold skips a day to imitate the distance between training and the later test days.

**Table 2. Validation folds.** *For the 28 Oct and gap folds, 20% of requests form a lockbox that is left out of every comparison.*

| Fold | Training days | Training rows | Validation day | Rows scored | Watch rate | Rows with an unseen post |
|---|---|---|---|---|---|---|
| 27 Oct | 25-26 Oct | 523,579 | 27 Oct | 521,118 | 4.95% | 12.5% |
| 28 Oct | 25-27 Oct | 1,044,697 | 28 Oct | 394,880 | 4.83% | 9.4% |
| gap fold | 25-26 Oct | 523,579 | 28 Oct | 394,880 | 4.83% | 20.0% |

Until 16 Nov a change was judged on the two day-folds. From 17 Nov it was screened on one seed and kept only if a three-seed run raised the blend on every fold, with the lower end of a 95% interval above zero; the two exceptions are named in Section 7. Intervals come from a paired bootstrap that resamples whole requests (300 resamples in this report). The unseen-post segment must not get worse. An accepted change was then scored once on the lockbox. A single-model gain above 0.002 triggered a leak audit before any verdict. On a 30-50% public share, the difference between two similar blends has a standard deviation of about 0.00004-0.00006, so public steps below 0.0001 are not evidence by themselves.

## 4. Features

All features are functions of one row, or of that row's ids looked up in tables built from training labels.

- **Row table.** Numeric columns as float32; each vector expanded to 32 columns; string ids mapped to integer codes with the vocabulary taken from train; the timestamp split into hour, minute of day and weekday. 603 raw columns enter the models.
- **Vector similarities.** Norms of the 14 vectors plus dot product and cosine for all 91 pairs: 196 columns. These carry about 27% of the tree model's gain and are worth +0.007 to +0.008 AUC at every training size (Figure 5).
- **Training-only lookups.** Smoothed target encodings (prior 30) and log history counts for 12 id columns: 24 columns. A training row on day d uses labels from days before d only; test rows use all training days. They carry under 1% of model gain.
- **Dropped.** The user id code (a frequency rank, unseen for 93% of test rows), raw post and creator ids, and, in the tree members of the final blend, the 448 raw vector dimensions: with the similarities present they only diluted column sampling.

## 5. Models and blend

**Table 3. Members of the final blend: seed-bag validation AUC by fold.** *XGBoost members stop early on the validation day and are refitted on all four days for 1.15 times the best round count.*

| Member | Targets | Seeds | Weight | 27 Oct | 28 Oct | Gap fold |
|---|---|---|---|---|---|---|
| XGBoost (tuned) | labels | 3 | 0.25 | 0.83710 | 0.83954 | 0.83852 |
| HistGBM | labels | 3 | 0.20 | 0.83621 | 0.83875 | 0.83752 |
| AutoGluon stack | labels | 1 | 0.20 | 0.83679 | 0.83942 | 0.83806 |
| MLP | labels | 8 | 0.05 | 0.83020 | 0.83285 | 0.83000 |
| Distilled XGBoost | 0.75 teacher + 0.25 label | 3 | 0.15 | 0.83702 | 0.83975 | 0.83844 |
| Distilled XGBoost d10 | 0.75 teacher + 0.25 label | 3 | 0.05 | 0.83683 | 0.83958 | 0.83829 |
| Distilled MLP | 0.75 teacher + 0.25 label | 8 | 0.10 | 0.83333 | 0.83638 | 0.83350 |
| **Blend** |  |  | 1.00 | **0.83790** | **0.84017** | **0.83910** |

Settings:

- **XGBoost (tuned):** depth 8, learning rate 0.03, min child weight 200, column sample 0.4, L2 20, L1 2.
- **HistGBM:** 255 leaves, min leaf 200, L2 20, feature sample 0.4, early stop on 10% of training rows.
- **AutoGluon stack:** 5 request-grouped bag folds; LightGBM, LightGBM-XT, CatBoost, XGBoost, ExtraTrees on two levels.
- **MLP:** quantile-normal inputs, embeddings for low-cardinality ids, 1024-1024-512 trunk, dropout 0.3.
- **Distilled XGBoost:** depth 8, learning rate 0.03, min child weight 50.
- **Distilled XGBoost d10:** depth 10, learning rate 0.02, column sample 0.2.
- **Distilled MLP:** same network as the MLP.

<img src="fig_members.png" alt="Member AUC by fold and blend weights">

*Figure 1. Left: validation AUC of each member's seed bag and of the final blend on the three folds. Right: blend weights; hatched bars are the distilled students.*

The blend converts each member's probability to log-odds, averages over seeds, takes the weighted mean and maps back with a sigmoid. No rank or normalisation over the test file is used, so a row's score does not change when other rows are added or removed; the build script checks this by rescoring a shuffled subset. Against rank averaging the log-odds blend differs by +0.00001 (28 Oct) and +0.00003 (gap fold). Weights were fitted on 27 Oct by a coordinate search on a 0.05 grid and checked on the other two folds, so 27 Oct blend numbers from `candW` onwards are in-sample for the weights.

## 6. Training-time distillation: an open question for the host

The three distilled members copy a teacher: an XGBoost model on the row features plus label-free cross-row features of the training file (request size, user timelines, post counters). Teacher targets are forward-chained: the target for a row of day D in user group k comes from a model fitted on days before D and on the other user groups of day D. A student is trained on 0.75 x teacher probability + 0.25 x label and uses row features only, in training and at inference. No cross-row quantity is computed on the test file.

An earlier version built teacher folds over all days including the validation day. Its validation scores were inflated (0.841) and its public score fell below `bl1` (`eb4`, 0.83339); those numbers were withdrawn and the teacher rebuilt as described above.

**Table 4. What distillation adds to the final blend: AUC difference in units of 0.0001, with 95% interval.** *"Hard-label blend" keeps the four non-distilled members at their final weights, rescaled to sum to one.*

| Comparison | 27 Oct | 28 Oct | Gap fold |
|---|---|---|---|
| Final blend minus hard-label blend | +1.6 [+0.7, +2.6] | +2.3 [+1.3, +3.4] | +1.2 [+0.2, +2.2] |
| Hard-label blend minus `candT` | +6.8 [+4.4, +9.2] | +4.5 [+2.2, +7.0] | +5.9 [+3.5, +8.7] |

The host has not said whether cross-row information used only to build training targets is within the rule. If it is not, the fallback is `candT` as submitted, or a rebuild of the final blend without the three students.

## 7. Results

**Table 5. Row-only submissions in order, 13 to 22 Nov.** *Targets: labels = hard labels only; mixed = some members trained on teacher targets. Validation columns show the corresponding blend on non-lockbox rows; "same" = validation blend unchanged from the row above.*

| File | Change | Targets | 27 Oct | 28 Oct | Gap fold | Public |
|---|---|---|---|---|---|---|
| `lgb3` | LightGBM, one seed | labels | - | - | - | 0.83096 |
| `bl1` | Four-model blend, one seed each | labels | 0.83688 | 0.83934 | 0.83807 | 0.83417 |
| `eb4` | Distilled students only (leaky teacher) | leaky | - | - | - | 0.83339 |
| `eb5` | Half bl1, half distilled students | mixed | - | - | - | 0.83437 |
| `candA` | bl1 with seed bags | labels | 0.83708 | 0.83953 | 0.83838 | 0.83443 |
| `candT` | Tuned XGBoost in the main slot | labels | 0.83706 | 0.83949 | 0.83839 | 0.83451 |
| `candTB` | Half candT, half distilled seed bags | mixed | 0.83729 | 0.83983 | 0.83863 | 0.83454 |
| `candTB_novec` | Raw vector dimensions dropped | mixed | 0.83741 | 0.83994 | 0.83877 | 0.83459 |
| `candW` | Blend weights fitted on 27 Oct | mixed | 0.83767 | 0.84005 | 0.83893 | 0.83468 |
| `candWH` | HistGBM seed bag added | mixed | 0.83780 | 0.84011 | 0.83904 | 0.83474 |
| `candWHL` | Per-row log-odds blend replaces test ranks | mixed | same | same | same | 0.83474 |
| `candWHA_tl2h` | AutoGluon stack added (partial, 2 h refit) | mixed | 0.83790 | 0.84017 | 0.83910 | 0.83481 |
| `candWHA` | AutoGluon stack added (full) | mixed | same | same | same | 0.83483 |

<img src="fig_progress.png" alt="Public score by submission and validation AUC by fold">

*Figure 2. Left: public score of each submitted file (filled: labels only; open: includes distilled members; cross: the withdrawn leaky-teacher file). Right: validation AUC of the same sequence of blends on the three folds.*

**Table 6. Gain of each step: AUC difference in units of 0.0001, with 95% interval from the request-level bootstrap.**

| Step | 27 Oct | 28 Oct | Gap fold |
|---|---|---|---|
| Seed bags (bl1 to candA) | +2.0 [+0.9, +3.1] | +1.8 [+0.6, +3.2] | +3.1 [+1.6, +4.5] |
| Tuned XGBoost (candA to candT) | -0.2 [-1.0, +0.8] | -0.4 [-1.2, +0.7] | +0.1 [-0.9, +1.0] |
| Distilled half added (candT to candTB) | +2.2 [+1.2, +3.2] | +3.4 [+2.1, +4.5] | +2.3 [+1.2, +3.4] |
| Raw vector dimensions dropped | +1.3 [+0.8, +1.7] | +1.1 [+0.6, +1.6] | +1.4 [+0.9, +2.0] |
| Weights fitted on 27 Oct | +2.5 [+1.7, +3.3] | +1.2 [+0.3, +2.2] | +1.7 [+0.8, +2.8] |
| HistGBM added | +1.4 [+0.5, +2.1] | +0.5 [-0.2, +1.4] | +1.1 [+0.3, +2.0] |
| AutoGluon stack added | +1.0 [+0.3, +1.7] | +0.6 [-0.1, +1.2] | +0.6 [-0.1, +1.3] |
| **Total, bl1 to candWHA** | +10.3 [+8.3, +12.3] | +8.2 [+6.2, +10.9] | +10.3 [+8.0, +12.8] |

The tuned XGBoost did not move the blend on validation: its single-model gain of +0.0001 to +0.0003 was within seed spread. It stayed because the later steps were measured on top of it. HistGBM clears zero on 27 Oct and the gap fold and touches zero on 28 Oct. The AutoGluon stack touches zero on both forward folds here; it had cleared them when measured against `candW`. Both were built on that near-miss evidence. The public score moved the same way (+0.00006 and +0.00009), which is within public-split noise.

**Table 7. Segments and lockbox for the three reference blends.**

| Blend | Seen post, 28 Oct | Unseen post, 28 Oct | Seen post, gap | Unseen post, gap | Lockbox, 28 Oct | Lockbox, gap |
|---|---|---|---|---|---|---|
| `bl1` | 0.84055 | 0.82543 | 0.84077 | 0.82532 | 0.83971 | 0.83824 |
| `candT` | 0.84069 | 0.82558 | 0.84111 | 0.82557 | 0.84027 | 0.83862 |
| `candWHA` | 0.84129 | 0.82696 | 0.84167 | 0.82683 | 0.84078 | 0.83920 |

## 8. What each member contributes

<img src="fig_contrib.png" alt="Member rank correlations and leave-one-out losses">

*Figure 3. Left: Spearman correlation between member seed bags on 28 Oct. Right: AUC lost when one member is removed and the remaining weights are rescaled (95% interval).*

The members agree closely (rank correlation 0.97-0.999), which is why each new member adds little. HistGBM and the AutoGluon stack give the largest leave-one-out losses, around 0.0001. The depth-10 distilled XGBoost is almost a copy of the depth-8 one (0.999) and contributes nothing measurable at its 0.05 weight.

## 9. Experiments that did not hold

<img src="fig_experiments.png" alt="Kept and rejected experiments with intervals">

*Figure 4. AUC change on the 28 Oct fold with 95% interval, as recorded when each decision was made. Left: changes measured inside the blend of the time. Right: feature and model ideas measured against a single XGBoost or the blend. Filled points were kept.*

**Table 8. Other rejected ideas: AUC change (27 Oct / 28 Oct where two numbers are given).**

| Idea | Result |
|---|---|
| Recency weighting (three half-lives; last 48 h only) | none beats uniform weights on both folds |
| Cohort watch rates (k-means) + 356 vector interactions | -0.00057 / +0.00003 |
| Collaborative-filtering embeddings (post, creator) | 0.00000 / -0.00013 |
| Cold-creator specialist model | 0.0000 to -0.0011 across mixing weights |
| Chronos-2 forecast of each post's hourly watch rate | 0.83879 against 0.83883 |
| TabM, TabR, feature-token Transformer as members | at most +0.00007 in the blend |
| Two-tower network, hard and distilled | fitted weight 0 |
| CatBoost member without raw ids | +0.00004 mean over folds (below the bar) |
| CatBoost member with raw ids as categories | -0.00010 to -0.00018 |
| Pairwise ranking objective for trees | 0.0006-0.0013 below log-loss |
| Regression on teacher log-odds | -0.0005 to -0.0010 |
| Hiding post history on 10% or 25% of training rows | 0.00000 on all folds |
| PCA of vectors, top-300 selection, leaf-wise trees, class weight | -0.00003 to +0.00003 |
| Dropping the 15 / 30 / 60 most drifting columns | within seed noise |
| Training weights from a train-vs-test classifier | -0.0004 to -0.0015 |
| Network with a within-request listwise loss | -0.005 from the listwise term |

Leaks found and removed along the way, each caught by a validation gain too large to be real or by a public score that did not follow:

- The user id code is a frequency rank, i.e. a rows-per-user count: validation 0.86658, public 0.81225. Removed from every model.
- A count of unseen-id codes used a vocabulary built over all training days and acted as a proxy for request size on the validation day (+0.024 single model). Rejected; the leak-free version adds 0.00000.
- Leave-one-group-out target encodings let trees decode the row's own label (validation 0.77, best round 0). Replaced by 5-fold out-of-fold statistics, which then added nothing.
- Teacher folds that included the validation day (Section 6).

## 10. What limits a row-only score

<img src="fig_limits.png" alt="Learning curve and watch rate by request size">

*Figure 5. Left: validation AUC against training rows for three feature sets (tuned XGBoost, 28 Oct). Right: watch rate by the number of rows in the request on 28 Oct.*

A request carries roughly the same number of watches whatever its size, so the watch rate of a row falls from 14.8% in single-row requests to 0.13% in requests of 20-49 rows. Request size is a cross-row count and is not available to a row-only model. A pairwise error analysis on 28 Oct shows the consequence: the row-only blend orders 84.0% of watched/unwatched pairs correctly; 63% of its wrong pairs put a watched row from a smaller request below an unwatched row from a larger one; 40% of its wrong pairs are fixed by request size alone; and 43% are wrong for every model we have, cross-row ones included. Estimating request size from the row's own features reaches R2 0.32 and adds nothing, because the trees already use that part. The search for a recoverable row-only error block found none.

The learning curve is still rising at the full training size (+0.0018 for the last doubling), so the remaining row-only gains would come from more training rows rather than new features.

<h2 style="font-size:12.5pt; border-bottom:1pt solid #333; padding-bottom:2pt">Part II. Cross-row method</h2>

## 11. What changes

Part II adds features computed across rows of the same file: the training file for training rows and the test file for test rows. They use `request_id` and counts over the rows being scored. The host's rule (Section 2) does not allow such features, so `xrb5` is not a row-only solution; it is documented here as the method behind the higher public score (0.88831). Everything from Part I stays: the row table, the similarities and the training-only lookups.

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

| Member | Share of blend | 27 Oct | 28 Oct |
|---|---|---|---|
| XGBoost, screened lags (3-seed bag) | 0.421 | 0.89110 | 0.89205 |
| XGBoost, post-counter changes | 0.128 | 0.88949 | 0.89055 |
| XGBoost, within-request shares of a first-stage score | 0.026 | - | 0.88818 |
| Request re-rankers (mean of 3) | 0.125 | - | 0.88574 |
| ExcelFormer, 256 columns | 0.300 | 0.88947 | 0.89036 |
| **Blend** | 1.000 | **0.89171** | **0.89185** |

The re-ranker is a row MLP followed by two attention layers across the rows of one request, so each row's score depends on the other rows of its request. ExcelFormer is a tabular Transformer trained on the 256 highest-ranked columns for 6 epochs. Blend weights inside the tree and re-ranker part were set on 28 Oct; the 70:30 split with ExcelFormer was fixed before its second-fold check.

## 14. Results

**Table 10. Cross-row submissions in order.** *Validation is the 28 Oct AUC, or the gain over the previous file where the comparison was made on non-lockbox rows.*

| File | Content | Validation | Public |
|---|---|---|---|
| `xr1` | XGBoost + request and user counts | 0.88852 | 0.88447 |
| `xrb1` | Blend of three XGBoost models | 0.88943 | 0.88560 |
| `xrb2` | Five XGBoost models + request re-rankers | 0.89006 | 0.88641 |
| `xrb3` | Post-counter models + request re-rankers | 0.89200 | 0.88794 |
| `xrb4` | xrb3 at 70% + ExcelFormer at 30% | +0.00036 over xrb3 | 0.88818 |
| `xrb5` | xrb4 with a 3-seed bag in the main slot | +0.00015 over xrb4 | 0.88831 |

Adding ExcelFormer raised the blend by +0.00043 [+0.00031, +0.00056] on 27 Oct and +0.00036 [+0.00024, +0.00049] on 28 Oct. The 3-seed bag in the main slot added +0.00011 [+0.00004, +0.00018] and +0.00015 [+0.00007, +0.00022], and +0.00015 [+0.00001, +0.00028] on the lockbox. Rejected on the same rule as Part I: tuned XGBoost settings, dropping raw vector dimensions, a seed bag in the second slot, refitted blend weights, a HistGBM member, an AutoGluon member, time-window counts, self-training on validation-day rows, listwise losses for the re-ranker, and averaging eight re-rankers.

Two caveats on the validation numbers. The 90 screened columns were chosen with labels of days before 28 Oct, which include 27 Oct, so the 27 Oct fold is slightly optimistic for the main model. The member with within-request shares of a first-stage score (2.6% of the blend) was built with folds over all days and carries the same leak family as the withdrawn teacher of Section 6.

## 15. What the difference between the two parts consists of

Section 10 showed that request size is the main thing a row cannot see. Three direct checks size it:

- One count added to the row-only XGBoost (rows in the request) gives 0.88673 / 0.88826 on validation and 0.88397 on the public board, against 0.83883 without it on 28 Oct.
- One bit added to `candWHA` ("the request has 20 or more rows", true for 1.3% of rows, applied as a fixed log-odds shift learned on train) gives 0.83568 public, +0.00085 over `candWHA`.
- An oracle that knows only log(request size) reaches 0.755 AUC alone; added as a shift to the row model it reaches 0.878.

So the 0.053 between `candWHA` and `xrb5` on the public board is information about the other rows of the request and the user's timeline, not a better model of the row. Within Part I, the levers we tested (Sections 7 to 10) were worth at most a few 0.0001 each and the last ones measured zero; we found no row-only change that closes any visible part of that distance. This is the evidence we have, not a proof that a higher row-only score cannot exist.

## 16. Code and artifacts

Repository: [https://github.com/Thebinary110/recsys-prediction-store](https://github.com/Thebinary110/recsys-prediction-store)

- **Full code used to generate the submissions:** [`code/`](https://github.com/Thebinary110/recsys-prediction-store/tree/main/code). `code/work/` holds feature preparation and training (`prep*.py`, `train_*.py`, `teacher_fc.py`), `code/loop/` the fold runner, evaluation and blend builders (`blend_candWHA.py` builds the Part I file; `xr/blend_xrb5.py` the Part II file), `code/analysis/` the diagnostics quoted in Sections 10 and 15. The base pipeline with exact commands is in [`pipeline/`](https://github.com/Thebinary110/recsys-prediction-store/tree/main/pipeline).
- **Trained model artifacts:** [`models/`](https://github.com/Thebinary110/recsys-prediction-store/tree/main/models), listed in [`ARTIFACTS.md`](https://github.com/Thebinary110/recsys-prediction-store/blob/main/ARTIFACTS.md) with sizes and checksums. Saved model files exist for the LightGBM members and the ExcelFormer network. The XGBoost, HistGBM, MLP and re-ranker scripts wrote fold and test predictions but not model files; those members are reproduced by refitting from the scripts with the seeds and round counts in the run logs.
- **This report:** [`report/`](https://github.com/Thebinary110/recsys-prediction-store/tree/main/report). `report/metrics.py` recomputes the Part I validation numbers from the saved fold predictions; `report/report.py` builds the figures, `report.md`, `report.html` and `report.pdf` from the files in `report/data/` alone.
