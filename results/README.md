# results

What the analysis produced: every forecast for the test and live weeks, the scores, the settings
each model chose, and the logs showing each test set was scored once. Everything here is written by
a script in `analysis/`; the file name's prefix says which.

The paper's numbers come from these files. `key_numbers.md` lists every number the paper cites
with the file and row it came from; `tables/` holds the paper's two LaTeX tables.

## forecasts/

One row per forecast case: a bus (`vid`), a target stop (`stpid`), an issue time (`issue_utc`, UTC)
and a lead (5, 10, 20 or 40 min). `bunched` is what happened (1 = the bus arrived less than 2 min
behind the bus ahead). Probabilities are columns named for the forecast.

| File | Cases | Forecasts in it | Written by |
|---|---|---|---|
| `forecasts_test.parquet` | test week | climatology (`static`, `seasonal`, `trailing`), `persist`, `schedule`, `analog` | `models.analogs.frozen test` |
| `forecasts_test_cal.parquet` | test week | the same plus `analog_cal` (calibrated) | `models.analogs.second_run` |
| `forecasts_logger.parquet` | test and live weeks, from the 30-s logger | as `forecasts_test`; `split` is `test_logger` or `live` | `models.analogs.frozen live` |
| `forecasts_live_cal.parquet` | live weeks | the same plus `analog_cal` | `models.analogs.second_run` |
| `boost_forecasts_{test,live}.parquet` | test / live | `boost` (gradient boosting), with `analog` and `analog_cal` alongside | `models.boosting.boosting score` |
| `dwell_forecasts_{test,live}.parquet` | test / live | `dwell` (the simulator), `boost`, `analog`, `analog_cal`; `pit` and `h_sim_median` describe the simulated headways | `models.simulator.dwell_sim score` |
| `cta_{test,live}.parquet` | cases where CTA had a prediction | `cta` (CTA's predicted gap turned into a probability), `pred_h` (that gap, min), `analog`, `trailing` | `cta.cta_compare` |

The live weeks (Nov 3 - Dec 7 2026) were forecast after the fact with the model frozen on Nov 2 and
only the inputs available at each issue time: a replay, not forecasts issued in real time. Gradient
boosting and the simulator were built after the freeze.

## Scores

| Files | What |
|---|---|
| `baselines_tune.csv`, `reliability_tune.csv`, `threshold_sensitivity_tune.csv` | The reference forecasts on the tune split; reliability; scores if "bunched" meant 1.5 or 2.5 min |
| `analogs_grid.csv`, `analogs_tune.csv`, `analogs_conditional.csv`, `analogs_choice.json` | The analog settings tried, the chosen ones (`K`, `m`, inputs) and their tune scores |
| `calibration.json`, `calibration_tune.csv` | The calibration chosen on the tune split |
| `test_scores.csv`, `test_conditional.csv`, `test_threshold.csv` | The test week, scored once |
| `test_both_ways.csv` | The test week three ways (archive inputs and truth; logger inputs with thinned or 30-s truth), to check the logger replay matches the archive |
| `live_scores.csv`, `live_conditional.csv`, `live_weekly.csv`, `live_scores_thinned_truth.csv` | The live weeks; by week; scored against the thinned truth as a check |
| `second_run.csv` | The frozen analogs with calibration, test and live |
| `boost_grid.csv`, `boost_choice.json`, `boost_scores.csv`, `boost_reliability.csv` | Gradient boosting |
| `dwell_slopes_*.csv` | Whether run times grow with the gap ahead (the simulator's go/no-go) |
| `dwell_model_beta.csv`, `dwell_noise.csv`, `dwell_tune_grid.csv`, `dwell_tune_scores.csv`, `dwell_choice.json`, `dwell_scores.csv`, `dwell_reliability.csv`, `dwell_conditional.csv` | The simulator: fitted run-time model, settings tried and chosen, scores |
| `holding_declared.json`, `holding_summary.csv`, `holding_swaps.csv` | The holding experiment: the plan declared before running, its results |
| `cta_dressing.json` | The error spread used to turn CTA's predicted times into probabilities |
| `cta_compare.csv`, `cta_compare_later.csv`, `cta_same_time.csv`, `cta_same_time_contrast.csv` | CTA against the models on the same cases; CTA scored from the models' own snapshot time |
| `frozen_check.json` | The frozen model reproduces its Nov 2 tune forecasts exactly |

`brier_skill` is 1 - (model's Brier score / climatology's); `bss_lo`/`bss_hi` are 95% bootstrap
intervals over whole service days and `bss_lo_bonf`/`bss_hi_bonf` are 98.75% (four leads compared
at once). `ign_gain_bits` is the ignorance gain over climatology in bits per case.

## Context

| Files | What |
|---|---|
| `route_shape_fit.csv` | How much of the bunching differences between 118 CTA routes length and frequency explain (R-squared 0.761) |
| `wait_time_halsted.csv`, `wait_time_halsted_restored.csv` | Average rider wait at Halsted against a perfectly even schedule |
| `ops_missing_summary.csv`, `ops_missing_by_state.csv`, `ops_restored_outcomes.csv`, `ops_schedule_check.csv`, `ops_dwell_tails_summary.csv`, `ops_examples.txt` | Where missing outcomes come from (mostly the arrival parser) and example trips |
| `qa_numbers.md` | The numbers behind `QA.md`: waits over 10 minutes, bunching by day type, morning vs afternoon, per-bus checks, game days, bus swaps |
| `game_schedule.csv` | Bears, Bulls, Blackhawks and White Sox home-game start times (ESPN and MLB Stats API), used by `qa_numbers.md` |

## Logs

`scoring_log.txt`, `boost_scoring_log.txt`, `dwell_scoring_log.txt` and `holding_log.txt` record when
each test set was scored. The boosting and simulator scripts refuse to score a set a second time;
the analogs' log shows one scoring per set. The declared plans (`*_choice.json`, `holding_declared.json`) are kept as written at
the time, wording included.

## Not here

Large intermediate files (simulator states and segments, the fitted simulator, per-case tables for
the holding and missing-outcome checks; about 105 MB) can be rebuilt by the scripts and are left
out. So are `data/derived/` (cases, headways; about 750 MB) and the raw archive: see
`collect/README.md` to rebuild them.
