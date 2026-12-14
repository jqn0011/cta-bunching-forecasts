# cta-bunching-forecasts

How far ahead can bus bunching be forecast? Probability forecasts for Chicago Transit Authority
route 79 (79th Street), scored against climatology, persistence, the schedule and CTA's own arrival
predictions.

Course project for ECE 5694 Nonlinearity and Predictability, Virginia Tech, Fall 2026.

## The question

A bus is **bunched** at a stop when it arrives less than 2 minutes after the previous bus in the
same direction. From where the buses are now, each forecast gives the probability that a given bus
will be bunched at a stop it should reach in 5, 10, 20 or 40 minutes. Forecasts are scored with the
Brier score and ignorance, as skill over the stop's own recent bunching rate (a trailing 4-week
climatology), with intervals from a bootstrap over whole service days.

The main model is an **analog** forecast: find the 100 past moments most like the present one and
count how often they ended bunched. It was frozen on Nov 2 2026, after the test week was scored once and before the five live weeks
were replayed.
Gradient boosting and a bus-by-bus simulator were built afterwards and are labeled that way.

## Result in one table

Frozen analogs, live weeks Nov 3 - Dec 7 2026 (replayed after the fact with only the inputs
available at each moment), skill over the trailing climatology with 98.75% intervals:

| Lead | Cases | Bunched | Analogs | Persistence |
|---|---|---|---|---|
| 5 min | 18,581 | 14.7% | 13.0% [11.5, 14.4] | 6.1% [4.9, 7.1] |
| 10 min | 17,735 | 15.2% | 7.4% [6.1, 8.7] | 1.8% [0.4, 3.0] |
| 20 min | 32,949 | 15.7% | 3.4% [2.6, 4.2] | 0.0% [-0.8, 0.8] |
| 40 min | 43,596 | 15.7% | 0.7% [0.1, 1.2] | -0.9% [-1.6, -0.1] |

Skill fades to almost nothing by 40 minutes. The scores and comparisons the paper cites, with their
source files, are in [`results/key_numbers.md`](results/key_numbers.md).

For plain-language answers to the questions this project keeps raising (why route 79, why two
minutes, how CTA compares, weekends, express buses), start with [`QA.md`](QA.md).

## What's here

```text
collect/     download the archive and timetables, record CTA's live feed, find stop arrival times
analysis/    build forecast cases, the baselines, the models, scoring, and the paper's figures
results/     scores, chosen settings, scoring logs, and every test and live forecast (forecasts/)
figures/     paper/ (the 9 figures in the paper) and diagnostics/ (checks drawn while models run)
config.toml  every setting in one place: route, stops, threshold, leads, dates, seeds, paths
```

Each folder has its own README; [`analysis/README.md`](analysis/README.md) is the map from
question to script to output, and lists known issues kept so the code reproduces the paper.

## Running it

Python 3.11 or newer (`tomllib`); the versions used are pinned in `requirements.txt` (Python 3.13.7).

```bash
pip install -r requirements.txt
python -m analysis.outputs.make_tables       # rebuilds results/tables/ from results/
python -m analysis.outputs.report_figures    # redraws figures/paper/ from results/ and data/derived/
```

Scripts run from the repo root as modules. The scores and tables rebuild from `results/` alone;
the forecasts in `results/forecasts/` let anyone recompute every score. Rebuilding the forecasts
themselves needs the raw data (several GB, not in git; the 5-minute archive alone is 1.5 GB): see [`collect/README.md`](collect/README.md)
for the order, then `analysis/README.md`. A CTA Bus Tracker key is needed only to record new live
data; set it in your shell as `CTA_API_KEY`, never in a file.

## Data

| Source | Coverage | Used for |
|---|---|---|
| Mansueto Institute StopWatch archive (bus positions every 5 min) | Oct-Dec 2024, Oct-Dec 2025, Sep-Oct 2026 | training, tuning, test week |
| Own CTA Bus Tracker logger (every 30 s: positions, CTA predictions, detours, alerts) | Oct 24 - Dec 9 2026 | live weeks, CTA comparison |
| CTA GTFS timetables (current, plus past versions via Transitland) | all dates | schedule baseline, stop locations |
| Midway Airport weather (Iowa Environmental Mesonet) | all dates | visibility, an analog input |
| Holidays, school days, clock changes (computed; CPS no-school days listed by hand) | all dates | calendar flags (collected; no model reads them, see `analysis/README.md`, known issue 1) |

Training data stop at service days before Oct 31 2026. Splits: training before Oct 1, tuning
Oct 1-23, test week Oct 24-30 (scored once), live weeks Nov 3 - Dec 7.

Data quality, checked against the 30-s logger and Mansueto's own arrival times:

- The archive's minute timestamps are truncated, which made arrivals look 31 s early; reading each
  stamp as the middle of its minute removes the bias. Remaining error: median 24 s, 90% within 60 s.
- For Oct-Dec 2024 and 2025, 96-97% of our archive arrivals match one in Mansueto's own stop-arrival
  data (same bus and stop, within 3 minutes). Ours run a median 30 s later: that is the midpoint
  correction above, which Mansueto's arrivals don't apply. Their copy we downloaded ends in July 2026,
  so the 2026 dates were checked against the logger only.
- Five archive days were never published (their daily files return 404) and are not in the data:
  2026-09-30, 10-02, 10-03, 10-16, 10-17. Oct 28-30 were rebuilt from the archive's raw snapshots
  (`collect/rebuild_archive_days.py`).

## Provenance

The results were produced by this code laid out flat in a private working repository during Fall
2026. It was reorganized into packages for publication, with settings gathered into `config.toml`;
after the move, the frozen model reproduces its Nov 2 tune forecasts exactly, and the tables, the
key numbers and the paper's figures are byte- or pixel-identical to the originals.

## AI use

This project was built with Claude Opus 5.5 (Anthropic) as an AI assistant. It helped with data visualization scripts, code debug, data retrieval scripts, and reorganized the codebase for publication.

## Attribution

Bus location archive: CTA StopWatch, Mansueto Institute for Urban Innovation, building on Chi Hack
Night's Ghost Buses project (methods: https://ghostbuses.com/methods). Real-time data: CTA Bus Tracker API, under CTA's
Developer Terms of Use; route and stop data provided by Chicago Transit Authority. Past timetables:
[Transitland](https://www.transit.land), under the [Transitland Terms](https://www.transit.land/terms).
Weather: Iowa Environmental Mesonet. Map tiles: (c) OpenStreetMap contributors.
