# ShareChat RecSys Challenge — experiment log

Task: predict the probability that a user watches a video post. Metric: ROC-AUC over all rows.
Data: 1.54 M training rows (25–28 Oct), 1.04 M test rows (28–31 Oct), 624 masked columns, about 5 % watched.

**Validation.** The last training day (28 Oct, 492,941 rows) is held out; models train on the earlier days. Every
"Val" number below is ROC-AUC on that day. "Public" is the public leaderboard score (40 % of test rows), shown only for
files submitted from the team account.

**Two tracks.**
- **Eligible:** each row is predicted from its own features plus lookup tables learned from training labels. No
  information from other rows of the scored file.
- **Non-eligible (cross-row):** adds features computed across rows of the same file (request size, user and post
  timelines). The host's rules exclude these from prizes.

## Summary

| Track | Best file | Val | Public |
|---|---|---|---|
| Eligible | `bl1.csv` | 0.83941 | **0.83417** |
| Non-eligible | `xrb3.csv` | 0.89200 | **0.88794** |

## Submissions (team account)

| File | Track | What | Val | Public |
|---|---|---|---|---|
| `lgb0.csv` | eligible (intended) | LightGBM baseline; user-id frequency code included (later found to be cross-row) | 0.86658 | 0.81225 |
| `lgb3.csv` | eligible | LightGBM + embedding similarities + time-aware target encodings | 0.83604 | 0.83096 |
| `bl1.csv` | eligible | rank blend: xgb3 0.4, xgb5 0.4, lgb3 0.1, nn3 0.1 | 0.83941 | **0.83417** |
| `xr1.csv` | non-eligible | XGBoost + request and user counts | 0.88852 | 0.88447 |
| `xrb1.csv` | non-eligible | blend xr1 / xr2 / xr5 | 0.88943 | 0.88560 |
| `xrb2.csv` | non-eligible | blend of 5 XGBoost + request re-ranker x3 | 0.89006 | 0.88641 |
| `xrb3.csv` | non-eligible | blend xr8 / xr7 / xr5 + request re-ranker x3 | 0.89200 | **0.88794** |
| `eb4.csv` | eligible | distilled row-only students (validation was leaky, see below) | 0.84127 (invalid) | 0.83339 |

`eb3.csv` (eligible distilled blend, same leak as eb4) was not submitted from the team account.

## Eligible track

### Baselines and feature sets

| Run | What | Val | Verdict |
|---|---|---|---|
| lgb0 | LightGBM, all columns including the user-id frequency code | 0.86658 | Public 0.81225: the frequency code is a rows-per-user count (cross-row) that vanishes on test |
| lgb1 | LightGBM without the user-id code | 0.82966 | Diagnosis confirmed: the code was worth +0.037 on val only |
| lgb2 | lgb1 also without raw post / creator ids | 0.82980 | Raw ids add nothing |
| lgb3 | + embedding dot/cosine for all 91 pairs of the 14 vectors, norms, time-aware target encoding of 12 id columns (earlier days only) | 0.83604 | Kept (public 0.83096) |
| xgb3 | XGBoost (GPU) on the lgb3 features | 0.83883 | Best single eligible model |
| xgb4 | + time-aware target encoding of 91 id pairs | 0.83865 | No gain |
| xgb5 | XGBoost depth 10 | 0.83894 | Kept for the blend |
| bl1 | rank blend xgb3 / xgb5 / lgb3 / nn3 | 0.83941 | Public 0.83417 (best eligible) |
| e1 | + per-post state learned from training, returning users' past watch rate | 0.83851 | No gain |
| c2 | + Chronos-2 forecast of each post's hourly watch rate (rolling cutoffs, train labels only) | 0.83879 | No gain; the forecast alone (0.642 AUC) is weaker than the plain past post rate (0.742) |

### Neural models

| Run | What | Val | Verdict |
|---|---|---|---|
| nn1 | MLP + embeddings of all id columns | peak 0.8304 at epoch 2, then down to 0.80075 | Overfits |
| nn2 / nn3 | MLP without high-cardinality ids, dropout 0.3, weight decay 1e-3 | 0.83267 / 0.83259 | Kept at 0.1 in bl1 |
| tw1 | two-tower style net (user tower, post tower, pair encoder) | 0.83333 | Adds nothing to the blend |
| cb1 | CatBoost (GPU) with time-ordered categorical statistics | 0.83384 | Overfits after 160 iterations |
| ftt1 | feature-token Transformer + contrastive pre-training (RecSys 2023 winner's recipe), 2 supervised epochs | 0.83270 | Below trees |
| ftt2 | same, 6 supervised epochs | 0.83768 | Below trees; blend +0.00005 (noise) |

ftt1 and ftt2 trained on teacher targets (see the leak note below), so their absolute numbers are suspect too.

### Loss functions

| Run | What | Val | Verdict |
|---|---|---|---|
| rk1 | XGBoost `rank:pairwise` on random groups of 2,000 rows (sampled AUC pairs) | 0.82753 | Worse than log-loss (0.83883) |

### Distillation (privileged-features distillation) — INVALID validation

A cross-row teacher (OOF AUC 0.8919) supplied soft targets for row-only students. The teacher's out-of-fold predictions
used folds by user over **all** training days including the validation day, so the students indirectly saw validation
labels. Every number in this table is inflated; the public score of eb4 (0.83339, below bl1's 0.83417) is the honest
result.

| Run | What | Val (leaky) |
|---|---|---|
| d_soft0.5 / d_soft1.0 | XGBoost on 50 % / 100 % teacher targets | 0.84009 / 0.84073 |
| d_x10 | XGBoost depth 10 | 0.84086 |
| d_lgb | LightGBM | 0.83977 |
| d_nn / d_tw | MLP / two-tower | 0.83790 / 0.83778 |
| d_t2 | teacher = cross-row XGBoost + re-ranker | 0.84070 |
| d_x11 | student on the e1 lookup features | 0.84077 |
| eb2 / eb3 / eb4 | blends of the above | 0.84124 / ~0.8412 / 0.84127 |

Fix before reuse: train the teacher only on days before the validation day.

### Train-vs-test drift (adversarial validation)

| Check | Result |
|---|---|
| Single-feature train-vs-test AUC | Top drifters are our own "times seen before" counts (`ten_*`): up to 0.82, mean 0.70. Train rows count 6–54 h of history, test rows 72 h |
| Rescale counts per hour of history (x2b) | Drift down to mean 0.62 / max 0.71; val 0.84062 (leaky setup) vs 0.84073 |
| Drop the 12 count columns | val 0.84064 vs 0.84073 (leaky setup): no loss, so they were removed for eb4 |

## Non-eligible track

| Run | What | Val | Verdict |
|---|---|---|---|
| diag_crossrow | lgb3 + rows-per-request, rows-per-user, requests-per-user | 0.88442 | Explains the 0.875–0.888 leaderboard cluster |
| xr1 | XGBoost + request/user counts, in-file post and creator counts, within-request ranks and means | 0.88852 | Submitted (0.88447) |
| xr2 | + user timeline gaps, neighbouring requests, deviations from user and request means | 0.88897 | Kept |
| xr3 / xr4 | deeper XGBoost / LightGBM on xr2 features | 0.88895 / 0.88650 | Blend members |
| xr5 | + within-request share and rank of a stage-1 row score | 0.88818 | No gain alone (stage-1 folds had the same validation-day leak; 4 % weight in xrb3) |
| xr6 | + change of each user's counters between consecutive requests | 0.88933 | Gain |
| xr7 | + change of post counters between consecutive appearances of the same post | 0.89055 | Biggest single step |
| xr8 | + 90 screened post-counter columns, look-ahead 1/2/5/10, rates | 0.89135 | Best single model |
| xr9 | + time-window counts (1 min to 6 h), longer lags, creator-keyed changes | 0.89117 | No gain |
| xr8_pl | self-training: validation-day rows added with soft predictions | 0.89142 | Noise; pseudo-labelling dropped |

### Request / user re-rankers (Transformer across the rows of a group)

| Run | What | Val | Verdict |
|---|---|---|---|
| rr1 | grouped by request, xr2 features, 4 epochs | 0.88574 | 0.2 blend weight |
| rr2 (+ seeds s1, s2) | 6 epochs | 0.88505 / 0.88512 / 0.88508 | Mean of 4 runs 0.88605 |
| rr3 | xr8 features, standardised | 0.88497 | Worse |
| rr_lw0.3 / rr_lw1.0 | + listwise softmax loss within the request (JRC-style) | 0.88358 / 0.88086 | Worse |
| rq_qt | grouped by request, xr8 features, rank-gauss inputs | 0.88621 | Better alone |
| ru1 | grouped by user timeline (windows of 32 rows) | 0.88629 | Better alone |
| ru2 / ru3 | user windows of 64 / wider network | 0.88534 / 0.88480 | Worse |
| all 8 re-rankers averaged | | 0.88804 | Blend 0.89205 vs 0.89200: no gain |

### Blends

| Blend | Val | Public |
|---|---|---|
| xrb1 | 0.88943 | 0.88560 |
| xrb2 | 0.89006 | 0.88641 |
| xrb3 | 0.89200 | 0.88794 |
| xrb3 + xr9 | 0.89206 | not submitted |

## Research checked

- **RecSys Challenge 2023 (ShareChat).** 1st Layer 6: feature-token Transformer with contrastive pre-training, ahead
  of tuned GBDT (tried as ftt1/ftt2). 2nd Intel: count encodings and graph embeddings. 9th Upstage: frequency
  encoding, time-aware target encoding, de-noising step-like features, adversarial validation (drift check tried).
- **Ranking losses** (RankNet, LambdaMART, XE-NDCG, JRC): order within groups, not one global AUC; tried, worse.
- **Deep AUC maximisation (LibAUC):** published on images; authors report degraded features from scratch; not tried.
- **Privileged-features distillation** (Alibaba PFD, CLID): tried; validation leak found, no public gain.
- **Forecasting models:** Chronos-2 tried (no gain). Timestral not run: same forecasting target.
- **Tabular foundation models / large pretrained models:** masked numeric columns give nothing to transfer; not tried.
