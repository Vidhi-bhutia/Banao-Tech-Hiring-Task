# Returns-risk evidence

## Forecast test and expected score

`predictions.csv` contains one relative risk score per order in `test_unlabelled.csv`, in the same row order and `order_id` sequence. Scores rank orders; they are not calibrated probabilities. Outcomes for July–September 2026 are unavailable, so no test score is claimed as observed performance. The brief does not name a leaderboard metric; based on the time-based holdout, the expected ranking performance is about **0.79 ROC-AUC** and **0.41 average precision**. This is an estimate, not a guarantee.

The submitted score distribution has mean 0.118 and median 0.072. These are score summaries only, not forecasts of the test-set return rate.

## Holdout results

The most recent labelled quarter, **1 April–30 June 2026**, was held out. The model was fit on the earlier 8,378 deduplicated orders; the holdout contains 2,126 orders with an 11.52% return rate. For the holdout cost scenario only, probability calibration used January–March scores from a model trained before January. The holdout itself was not used to fit either model or calibrator. The final model is refit on all labelled orders; its scores are emitted as relative rankings because calibration did not transfer reliably across that refit.

| Measure | Result |
|---|---:|
| ROC-AUC | 0.787 |
| Average precision (baseline = 0.115 prevalence) | 0.415 |
| Brier score | 0.0848 |
| Log loss | 0.293 |
| Accuracy at probability 0.50 | 89.5% |
| Accuracy if every order is called “not returned” | 88.5% |
| Precision in highest-scored 10% | 41.8% |
| Precision in highest-scored 20% | 30.8% |

The 95% accuracy request is **not met**. The all-negative baseline shows why accuracy alone is not a useful promise: it is already close to 90% despite identifying no returns.

## Decision threshold scenario (not a causal result)

The policy gives Rs 1,150 average return cost, Rs 45 per completed confirmation call, and a prior-pilot estimate that calls prevent 35% of returns among called orders. These imply a probability break-even point of `45 / (0.35 × 1,150) = 11.18%`, before any unmeasured side effects. This threshold is shown only as a calibrated holdout scenario; it is **not** an action rule for the final model or test scores.

At that threshold, the holdout would have sent **732 of 2,126 orders (34.4%)** to call review. **173 returned (23.6% precision)**, capturing **70.6% of all holdout returns**. If the 35% pilot effect transfers, this corresponds to 60.6 returns avoided, Rs 69,633 of return cost avoided, and Rs 32,940 in calls: **about Rs 36,693 net per 2,126 orders**. This is a retrospective, assumption-dependent scenario—not realized savings, causal evidence, or a forecast of the unlabelled test period. It excludes customer friction and other contact costs.

At a top-decile pilot volume, 41.8% of selected holdout orders returned. Use this only to set a manageable pilot cohort, then measure outcomes with a randomized call/no-call comparison. Do not use this model to hold dispatch.

## How it fails / safeguards

- At the 11.18% threshold, 559 called orders did not return, and 72 of 245 returns were not called. Calls have a cost; missed returns remain.
- In the future quarter, return behavior, product mix, prices, gateway handling, or customer data may shift. The held-out quarter is only one temporal test.
- Final scores are relative rankings, not trusted probabilities. Do not apply a cost threshold to them. Re-check calibration prospectively before any cost-based use. Explanations are model associations, not causes.
- Partner re-import duplicates were collapsed (651 repeated IDs; labels agree). Service-event and pickup fields leak post-return information and were excluded. Raw notes were dropped to avoid memorizing personal access details; source, IDs, and exact pincodes are not features.
- Shield-member status is retained as a broad risk feature, but the UI explicitly recommends no automatic hold. Customer-reference misses are returned as warnings.

## Verification

`python -m unittest -v test_app` passes three focused tests: post-outcome/free-text exclusion, duplicate conflict handling, and scoring with an unknown customer reference. Live checks passed: screen `GET /` returned 200; valid `POST /api/predict` returned a score and reasons; a missing-fields request returned 400; browser score/reset and the unknown-reference warning passed. `predictions.csv` has 2,096 rows, the expected two columns, matching input order IDs, and finite scores between 0 and 1.
