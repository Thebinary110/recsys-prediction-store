# ShareChat eligible pipeline: what produces bl1 (public 0.83417)

## Files
| File | Role |
|---|---|
| `prep.py` | Base row table from `data/{train,test}.parquet` -> `work/cache/{train,test}.feather` + `meta.json`. Numerics to float32; each 32-d list column expanded to `<col>_0..31`; string ids to integer codes (vocabulary from train, values seen < 5 times -> -1); `feature1` timestamp -> hour, minute-of-day, weekday, date. |
| `prep2.py` | Extra row features -> `work/cache/{train,test}_x2.feather`: norms, dot and cosine for all 91 pairs of the 14 vectors; smoothed target encodings (`te_*`, prior 30) and log past-row counts (`ten_*`) for 12 id columns. A train row on day d uses labels of days < d only; test rows use all training days. |
| `train_xgb.py` | XGBoost GPU hist. Validation = last day in the table (`VALDAY` cuts the table, giving the 27 Oct fold). Early stopping on validation, then a full refit for `1.15 x best_iter`. Also holds switches tried and rejected: `HALFLIFE`/`LASTH` recency weights, `SOFT` distillation (invalid: teacher folds leaked the validation day), `PSEUDO`. |
| `train_lgb.py` | LightGBM version (lgb3 in the blend). |
| `eval_xrb4.py` | Example of the two-fold, request-grouped paired bootstrap used to accept or reject a change. |
| `schema.csv` | All 1,279 columns of train.feather + train_x2.feather: source script, raw column, raw dtype, entity (user / item / cross / const, from a header audit), kind, dtype, missing fraction and distinct values on a 200k sample, and whether xgb3 uses it. |

## Exact runs
```
python work/prep.py; python work/prep2.py
X2=x2 DROP=feature5,feature18,feature24,feature23 python work/train_xgb.py xgb3 full        # val 0.83883
X2=x2 DROP=feature5,feature18,feature24,feature23 PARAMS='{"max_depth":10,"learning_rate":0.02,"colsample_bytree":0.2,"min_child_weight":100,"reg_lambda":50}' python work/train_xgb.py xgb5 full   # val 0.83894
# second fold: add VALDAY=2026-10-27
```
bl1 = rank blend 0.4 xgb3 + 0.4 xgb5 + 0.1 lgb3 + 0.1 nn3 (val 0.83941, public 0.83417).

## Columns that matter for the next experiments
- `feature5` = user id. Dropped: its code was a frequency rank (cross-row), and it is -1 (unseen) for 93 % of test rows.
- `feature23` = creator id (about 13k values). `feature18` / `feature24` = post ids. Raw codes dropped. Their history enters only through `te_*` / `ten_*`.
- Vectors: user `feature26`-`feature32`, post `feature40`-`feature46`, 32 dims each.
- `ten_*` drift between train and test (adversarial AUC up to 0.82). Dropping them is neutral, and later runs drop them.
- Not usable on the eligible track: anything counted across rows of the scored set (rows per request, user, or post in test). The host rules these not prize-eligible.

## Data and folds
- Train 1,537,638 rows (25 Oct 18:00 - 28 Oct 18:00); test 1,037,090 rows (28-31 Oct); watch rate about 5 %.
- Folds: train <= 26 Oct -> val 27 Oct; train <= 27 Oct -> val 28 Oct. 25 Oct is only about 32k rows, so it has no fold of its own.

## Results already measured (both folds unless noted)
- Cold creators (< 1,100 training rows; 42-45 % of validation rows): AUC 0.80 vs 0.862 / 0.867 for well-known creators. Posts with < 20 rows: 0.824 vs 0.858. Within user-post similarity quartiles AUC is 0.78-0.82.
- Recency weighting: no weights 0.83642 / 0.83879 was best; four half-life and last-N-hours settings were all worse.
- Vector interactions + k-means cohort rates (`prep_x15.py`): -0.00057 / +0.00003. Cohort rates only: -0.00018 / +0.00011. Rejected.
- TabM 0.83515 (28 Oct), TabR 0.83368, FT-Transformer 0.83768, Chronos-2 time-series features 0.83879: none adds more than +0.0001 to the blend.
- Blending eligible with non-eligible models lowers AUC at every weight.
