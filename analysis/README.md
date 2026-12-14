# analysis: from arrival times to scored forecasts

The question: given where route 79's buses are now, what is the probability that a bus arrives at
a stop less than 2 minutes behind the bus ahead, 5, 10, 20 or 40 minutes from now? And how much
better is that probability than simply knowing how often that stop bunches at that hour?

Every script runs from the repo root as a module, for example
`python -m analysis.models.analogs.frozen check`. Settings (route, stops, the 2-minute threshold,
leads, split dates, seeds) come from `config.toml`. Inputs come from `collect/` (run that first);
outputs go to `data/derived/` (large, not in git), `results/` (scores; every test and live
forecast is in `results/forecasts/`), `figures/paper/` (the paper's
figures) and `figures/diagnostics/` (checks drawn while models run; see `figures/README.md`).

## Where to look

| Folder | What it holds | Start with |
|---|---|---|
| `data/` | Turning arrivals into headways, bunching labels and forecast cases; the train/tune/test/live splits | `build_dataset.py` |
| `scoring/` | The scores every model is judged by: Brier score, ignorance, skill against climatology, reliability, bootstrap intervals | `evaluate.py` |
| `baselines/` | The reference forecasts: climatology (static, seasonal, trailing 4 weeks), persistence, schedule; and the error spread used to turn CTA's predicted times into probabilities | `baselines.py` |
| `models/analogs/` | **The main model**, frozen on Nov 2 2026: nearest past situations (k-nearest neighbors), then calibration, then the frozen model applied to cases it never saw | `analogs.py`, then `frozen.py` |
| `models/boosting/` | Gradient boosting on the same inputs, built after the freeze | `boosting.py` |
| `models/simulator/` | A bus-by-bus simulator: first a test of whether run times grow with the gap ahead, then the simulator, then a "what if a dispatcher held the bus" experiment | `dwell_slopes.py`, `dwell_sim.py`, `holding_sim.py` |
| `cta/` | CTA's own arrival predictions as a forecast, compared with the models on the same cases | `cta_compare.py` |
| `context/` | Not forecasts: route 79 against every CTA route, rider waits at Halsted, where missing outcomes come from, and the numbers behind `QA.md` | `route_shapes.py`, `wait_time.py`, `ops_missing.py`, `qa_numbers.py` |
| `outputs/` | The paper's figures and tables and the file of numbers it cites, drawn only from `results/` | `report_figures.py`, `make_tables.py` |

The context work explains why bunching matters and where route 79 sits. The models, baselines and
CTA comparison answer the forecasting question. Only `models/analogs/` was fixed before the test
data were seen; boosting and the simulator came later and are labeled that way everywhere.

## Run order

```text
collect/parse_arrivals.py both                      arrival times (see collect/README.md)

analysis.data.build_dataset all                     headways, schedule, weather, forecast cases
analysis.baselines.baselines                        reference forecasts on the tune split; CTA error fit
analysis.scoring.evaluate                           scoring tools, checked on the baselines
analysis.models.analogs.analogs                     choose the analogs' settings on the tune split
analysis.models.analogs.calibrate                   calibration curves (used by the second run)
analysis.data.live_pings                            30-s logger -> 5-min inputs and 30-s truth
analysis.data.live_cases                            forecast cases for the test week and live weeks
analysis.models.analogs.frozen check                must reproduce the Nov 2 tune forecasts exactly
analysis.models.analogs.frozen test                 score the test week, once
analysis.models.analogs.frozen live                 score the five live weeks (replayed)
analysis.models.analogs.second_run                  the frozen analogs plus calibration
analysis.cta.cta_compare                            CTA's predictions as probabilities

analysis.models.boosting.boosting tune | score      after the freeze
analysis.models.simulator.dwell_slopes all          go/no-go for the simulator
analysis.models.simulator.dwell_sim fit | tune | declare | score | states
analysis.models.simulator.holding_sim run | summarize | swaps
analysis.cta.cta_compare_later                      every model against CTA, same cases
analysis.cta.cta_same_time                          CTA scored from the models' own snapshot time

analysis.context.route_shapes                       shape and bunching for every CTA route
analysis.context.route_shape_figure                 the cross-route figure and its R-squared
analysis.context.ops_missing                        why some outcomes are missing
analysis.context.wait_time restored                 average rider wait at Halsted
analysis.context.qa_numbers                         numbers behind QA.md -> results/qa_numbers.md
analysis.context.qa_numbers schedules               re-download the game schedule (optional)

analysis.outputs.report_figures | corridor_figures | cover_map report | explainer_figure
analysis.outputs.make_tables                        LaTeX tables -> results/tables/
analysis.outputs.key_numbers                        every number the paper cites -> results/key_numbers.md
```

`build_dataset weather` and `live_cases` download Midway Airport weather from the Iowa Environmental
Mesonet, and `qa_numbers schedules` downloads home-game schedules from ESPN's unofficial schedule
feed and the MLB Stats API; everything else reads local files.

## What produces each part of the paper

| Paper | Script | Output |
|---|---|---|
| Corridor strips (where and when buses bunch) | `outputs/corridor_figures.py strips` | `figures/paper/corridor_strips.png` |
| Route map | `outputs/corridor_figures.py map` | `figures/paper/route_map.png` |
| Network locator | `outputs/cover_map.py report` | `figures/paper/network_locator.png` |
| How a forecast and its score work | `outputs/explainer_figure.py` | `figures/paper/forecast_explainer.png` |
| Skill against lead time; skill when already bunched; reliability; CTA comparison; later models | `outputs/report_figures.py` | `figures/paper/skill_vs_lead.png`, `skill_when_bunched.png`, `reliability.png`, `cta_comparison.png`, `later_models.png` |
| Table of headline scores | `outputs/make_tables.py` | `results/tables/table_scores.tex` |
| Table of every model against CTA | `outputs/make_tables.py` | `results/tables/table_cta.tex` |
| "Length and frequency explained 76%" | `context/route_shape_figure.py` | `results/route_shape_fit.csv` |
| Rider waits at Halsted | `context/wait_time.py restored` | `results/wait_time_halsted_restored.csv` |
| The scores and comparisons in the text | `outputs/key_numbers.py` | `results/key_numbers.md` |
| Numbers behind `QA.md` (waits over 10 min, day types, patterns, game days, bus swaps) | `context/qa_numbers.py` | `results/qa_numbers.md` |

## Terms

| Term | Meaning here |
|---|---|
| case | One forecast: a bus, a target stop ahead of it, an issue time and a lead. |
| lead | 5, 10, 20 or 40: the bus's expected travel time to the target stop, in minutes (each lead is a window, e.g. 18-22 min for 20). |
| bunched | The bus arrives at the target less than 2 minutes after the previous bus in the same direction. |
| climatology | How often that stop bunched at that hour and day type. The reference is the trailing 4 weeks, so it tracks the season. |
| persistence | A forecast from whether the bus is bunched right now. |
| analogs | The 100 past cases most like the current one (bus positions, recent headways, gaps to the buses ahead and behind, hour, day type, visibility); the forecast is the share that ended bunched, shrunk toward climatology. |
| Brier score | Mean squared difference between the probability and what happened (1 or 0). Lower is better. |
| ignorance | -log2 of the probability given to what happened, in bits. Lower is better. |
| skill | 1 - (model's Brier score / climatology's). 13% skill = a 13% lower Brier score. |
| tune / test / live | Oct 1-23 (choose settings), Oct 24-30 (scored once), Nov 3 - Dec 7 2026 (the frozen model replayed on logger data). Training is everything before Oct 1. |
| replay | The live weeks were forecast after the fact, with the model frozen on Nov 2 and only inputs available at each issue time. Not issued in real time. |
| interval | Bootstrap over whole service days; 98.75% when four leads are compared at once (Bonferroni). |

## Known issues, kept so the code reproduces the paper's numbers

These were found after the results. Fixing any of them changes the published numbers, so the code
keeps them and they are listed here instead.

1. **Day type ignores holidays.** Weekday, Saturday and Sunday come from the day of the week only
   (`baselines.py`, `build_dataset.py`). The calendar flags from `collect/build_calendar.py` are
   carried in the cases but no model reads them, so Thanksgiving (Sunday service) counted as a
   weekday. That day bunched 8.1% of the time; climatology said 15.8%; as a Sunday it would have
   said about 11%.
2. **Training cases take their service day from the arrival, not the issue time**
   (`build_dataset.py`). 249 of 721,119 cases between 2 and 3 am look up the next day's schedule and
   climatology. `live_cases.py` already uses the issue time.
3. **Splits go by local calendar date before the 3 am service-day shift** (`split_of` in
   `build_dataset.py` and `live_cases.py`). This leaves small slivers that count as separate days in
   the bootstrap: 30 cases on Oct 23 in the test week, 43 on Nov 2 in the live weeks. They move the
   intervals by 0.002 or less.
4. **A short look-ahead in about 1% of cases.** A case's last headway can use the bus ahead's
   arrival before that bus's closing ping came in (median about 40 s early). It slightly flatters
   short-lead persistence and analogs. Reported by an outside review; the counts were not re-checked.
5. **Clip before fill.** In `analogs.py` and `frozen.py` the recent headways are clipped to 0-20 min
   before missing values are filled with the scheduled headway, which reaches 1,399 min overnight.
   This inflates those features' spread; measured on tune cases, fixing it slightly helps the analogs.
6. **CTA's probabilities have a floor of 2.5%.** The conversion in `cta_compare.py` puts 2.5% beyond
   the fitted error quantiles, so 16-23% of CTA's probabilities sit exactly there. It penalizes CTA,
   mostly at 10-20 min.
7. **CTA's published comparison used fresher bus positions than the models** (about 12 s old against
   2.1 min). `cta/cta_same_time.py` scores CTA from the models' own snapshot time.
8. **Missing outcomes come mostly from the parser** (`collect/parse_arrivals.py` drops a whole trip
   after one backward jump over 300 ft). This lowers the live bunched share by about 0.8 points;
   `context/ops_missing.py` traces it.

## Practical notes

- `models/analogs/second_run.py` loads `data/derived/calibration_maps.pkl`, which stores its classes
  under the name `__main__`. It works because `second_run` imports `IsotonicMap` and `LogisticMap`
  into its own namespace; keep that import line.
- `frozen.py check` is the guard after any change: it must reproduce all 62,583 tune forecasts
  exactly.
- This folder was reorganized for publication. The results were produced by the same code laid out
  flat. After the move, `frozen.py check`, `make_tables`, `key_numbers` and every figure in
  `outputs/` reproduce the originals exactly.
