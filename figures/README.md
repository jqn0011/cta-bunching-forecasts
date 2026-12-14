# figures

Two folders, for two audiences.

- `paper/`: the 9 figures in the paper, drawn at the size they print (6.5 in wide or less, 7.5-9 pt type).
- `diagnostics/`: checks the model scripts draw while they run. They show how settings were chosen
  and whether a model behaves; the paper doesn't print them.

Every image here is drawn by a script in `analysis/`; nothing is edited by hand. To redraw, run the
script named below from the repo root (paths and settings come from `config.toml`).

## paper/

| File | What it shows | Script |
|---|---|---|
| `corridor_strips.png` | Where and when route 79 bunches: the route as a line, one strip per time of day and direction, darker = more bunching (weekdays, 5-minute archive); a red outline marks Halsted eastbound, 3-7 pm | `analysis.outputs.corridor_figures strips` |
| `route_map.png` | The same rate on a street map, weekday 3-7 pm; a red ring marks Halsted eastbound (30.2%), the paper's example stop | `analysis.outputs.corridor_figures map` |
| `network_locator.png` | Every CTA bus and 'L' route in gray, route 79 highlighted | `analysis.outputs.cover_map report` |
| `forecast_explainer.png` | How one forecast is made (analogs; CTA's predicted gap turned into a probability) and how it is scored (Brier, ignorance) | `analysis.outputs.explainer_figure` |
| `skill_vs_lead.png` | Brier skill and ignorance gain over climatology at 5, 10, 20 and 40 minutes, for tuning, test and replay | `analysis.outputs.report_figures` |
| `skill_when_bunched.png` | Skill split by whether the bus was already bunched when the forecast was issued | `analysis.outputs.report_figures` |
| `reliability.png` | Forecast probability against how often bunching happened, original and calibrated | `analysis.outputs.report_figures` |
| `cta_comparison.png` | Weekly analog skill, and every forecast against CTA's predictions on the same arrivals | `analysis.outputs.report_figures` |
| `later_models.png` | Gradient boosting and the bus-by-bus simulator (built after the freeze) against the frozen analogs | `analysis.outputs.report_figures` |

Colors keep one meaning across the paper: navy = the frozen analogs (the main model, drawn
thickest), lighter blue = calibrated analogs, orange = CTA, purple = gradient boosting, teal = the
simulator, dashed gray = persistence. Bunching rates use one blue ramp, light to dark. Red appears only on Halsted eastbound, 3-7 pm, in
the two corridor figures.

Map tiles in `route_map.png`: (c) OpenStreetMap contributors. Bunching rates: CTA StopWatch archive
(Mansueto Institute). Route lines: Chicago Transit Authority.

## diagnostics/

These are the images as the scripts last drew them in Fall 2026. Rerunning a script overwrites its
image. They were drawn before the paper's palette was settled, so their colors don't follow it
(boosting is teal here, purple in the paper).

| File | What it checks | Script |
|---|---|---|
| `eval_skill_vs_lead_tune.png` | The baselines' skill by lead on the tune split (the scoring tools, checked on simple forecasts) | `analysis.scoring.evaluate` |
| `eval_reliability_tune.png` | Reliability of the baselines on the tune split | `analysis.scoring.evaluate` |
| `eval_threshold_sensitivity_tune.png` | How the baselines' scores move if "bunched" means under 1.5, 2 or 2.5 min | `analysis.scoring.evaluate` |
| `analogs_skill_vs_lead_tune.png` | The chosen analog settings against the baselines, tune split | `analysis.models.analogs.analogs` |
| `analogs_reliability_tune.png` | Reliability of the chosen analogs, tune split | `analysis.models.analogs.analogs` |
| `calibration_tune.png` | The calibration curves fit to the analogs | `analysis.models.analogs.calibrate` |
| `boost_vs_analogs.png` | Gradient boosting against the analogs: ignorance gain by lead (test and live weeks) and reliability at each lead | `analysis.models.boosting.boosting score` |
| `dwell_shape.png` | Whether a bus's run time grows with the gap ahead of it (the simulator's go/no-go) | `analysis.models.simulator.dwell_slopes` |
| `dwell_slopes_by_segment.png` | That slope along the route, segment by segment | `analysis.models.simulator.dwell_slopes` |
| `dwell_slopes_by_day.png` | That slope day by day, to see whether it holds | `analysis.models.simulator.dwell_slopes` |
| `route_shape_vs_bunching.png` | Across 118 CTA routes: bunching against length, frequency and shape | `analysis.context.route_shape_figure` |

Some scripts can also draw slide versions (`corridor_figures` without `report`, `cover_map` without
`report`, `route_shape_figure --slide`). Those go to `diagnostics/` too and aren't kept here.
