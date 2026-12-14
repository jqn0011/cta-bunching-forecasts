"""
Dwell feedback, step 1 (go/no-go): does a bus's run time grow with its headway?

    python -m analysis.models.simulator.dwell_slopes segments   # build segment run times (logger30, archive)
    python -m analysis.models.simulator.dwell_slopes fit        # slopes, stability, figures
    python -m analysis.models.simulator.dwell_slopes all

Passenger counts are unobserved (CTA's psgld is always N/A, decisions D11/H7),
so this measures what passengers do to the bus instead of counting them. The
Newell-Potts feedback says a bus that comes long after the one ahead finds more
people waiting, dwells longer and falls further behind. Its footprint is a
positive slope of segment run time on the headway the bus had when it entered
the segment.

Segments run between "timing stops" at the major cross streets, about every
half mile (20 per direction), and include all ten forecast targets. For each
trip and segment:

    run_min   arrival at the segment's end stop - arrival at its start stop
    h         the bus's headway at the start stop (time since the previous bus
              of any pattern, the same definition as the bunching event)
    h_up      the same bus's headway one timing stop upstream (instrument)

Slopes use the within estimator: run time and headway are demeaned inside
cells of (segment, hour, service day), so traffic that slows every bus in an
hour, and the schedule's own pattern by hour, cancel; what is left compares
buses running the same segment in the same hour of the same day.

Measurement error in the entry time pushes the slope DOWN, not up: an entry
stamp that is late by e makes the headway longer by e and the run time
shorter by e. The instrument (headway one timing stop upstream, measured from
a different stop) removes that bias. The 30-s logger has small stamp errors;
the 5-min archive has about 24 s median error (README).

Sources: 'logger30' (Oct 24 - Dec 8 2026, 30-s pings) and 'archive' (Oct-Dec
2024, Oct-Dec 2025, Sep-Oct 2026, 5-min pings). Splits follow decisions F1.
Nothing here is fit for forecasting; dwell_sim.py fits its run-time model on
the archive's training split only.

Writes results/dwell_segments_{source}.parquet, results/dwell_slopes_*.csv,
figures/diagnostics/dwell_*.png
"""

import sys
import time
from pathlib import Path

import matplotlib


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

D, RES, FIG = path("data") / "derived", path("results"), path("figures_diagnostics")
FIG.mkdir(parents=True, exist_ok=True)
TZ = CFG["project"]["timezone"]
SEED = CFG["scoring"]["seed"]

# Timing stops, in travel order, from the full patterns (1599 West, 1612 East).
# Major cross streets about half a mile apart; every forecast target is one.
TP = {
    "West": [("17868", "Lake Shore Dr"), ("2604", "Exchange"), ("17348", "Yates"), ("2616", "Jeffery"),
             ("2621", "Stony Island"), ("2627", "Greenwood"), ("2630", "Cottage Grove"),
             ("2634", "King Dr"), ("2641", "Red Line"), ("2646", "Vincennes"), ("17349", "Halsted"),
             ("15329", "Racine"), ("2661", "Ashland*"), ("18804", "Damen"), ("2670", "Western*"),
             ("2674", "California"), ("2679", "Kedzie*"), ("2683", "St. Louis"), ("2689", "Pulaski*"),
             ("2692", "Kostner"), ("2698", "Cicero*")],
    "East": [("18294", "Ford City"), ("2716", "Cicero"), ("15530", "Kostner"), ("2728", "Pulaski"),
             ("2733", "St. Louis"), ("2737", "Kedzie"), ("2742", "California"), ("15685", "Western Term."),
             ("2750", "Damen"), ("2754", "Ashland"), ("2758", "Racine"), ("2762", "Halsted*"),
             ("2769", "Vincennes"), ("17097", "Red Line*"), ("18333", "King Dr"), ("2785", "Cottage Grove*"),
             ("2788", "Greenwood"), ("2794", "Stony Island*"), ("17697", "Jeffery*"), ("2805", "Yates"),
             ("2811", "Exchange")],
}
TOD = [(0, 6, "night 0-6"), (6, 9, "am peak 6-9"), (9, 15, "midday 9-15"), (15, 19, "pm peak 15-19"),
       (19, 24, "evening 19-24")]
H_MAX = 30          # headways beyond this are service gaps, not the regime of interest
RUN_MAX_FACTOR = 4  # run times beyond 4x the segment median are detours, breakdowns or layovers


def split_of(dates):
    d = dates.astype(str)
    s = np.full(len(d), "train", dtype=object)
    s[(d >= "2026-10-01") & (d < "2026-10-24")] = "tune"
    s[(d >= "2026-10-24") & (d <= "2026-10-30")] = "test"
    s[(d >= "2026-10-31") & (d < "2026-11-03")] = "gap"
    s[d >= "2026-11-03"] = "live"
    return s


def tod_of(hour):
    out = np.empty(len(hour), dtype=object)
    for lo, hi, name in TOD:
        out[(hour >= lo) & (hour < hi)] = name
    return out


# ------------------------------------------------------------------ segments

def segments(source):
    """One row per (trip, segment): run time, entry headway, upstream headway."""
    t0 = time.time()
    stops = [s for d in TP.values() for s, _ in d]
    cols = ["trip", "vid", "pid", "direction", "stpid", "arr_utc", "bracket_s", "headway_min",
            "headway_valid", "service_date"]
    a = pq.read_table(D / f"headways_{source}_79.parquet", columns=cols,
                      filters=[("stpid", "in", stops)]).to_pandas()
    frames = []
    for direction, tps in TP.items():
        idx = {s: k for k, (s, _) in enumerate(tps)}
        x = a[(a.direction == direction) & a.stpid.isin(idx)].copy()
        x["k"] = x.stpid.map(idx).astype("int16")
        # One arrival per trip and stop (a trip passes a stop once).
        x = x.sort_values(["trip", "k", "arr_utc"]).drop_duplicates(["trip", "k"])
        x["h"] = np.where(x.headway_valid, x.headway_min, np.nan)
        nxt = x.groupby("trip").shift(-1)
        prv = x.groupby("trip").shift(1)
        ok = (nxt.k == x.k + 1)
        s = pd.DataFrame({
            "trip": x.trip, "vid": x.vid, "pid": x.pid, "direction": direction, "seg": x.k,
            "entry_utc": x.arr_utc, "service_date": x.service_date.astype(str),
            "run_min": (nxt.arr_utc - x.arr_utc).dt.total_seconds() / 60,
            "h": x.h, "h_up": np.where(prv.k == x.k - 1, prv.h, np.nan),
            "bracket_in": x.bracket_s, "bracket_out": nxt.bracket_s})[ok.to_numpy()]
        frames.append(s)
    s = pd.concat(frames, ignore_index=True)
    loc = s.entry_utc.dt.tz_convert(TZ)
    s["hour"] = loc.dt.hour.astype("int8")
    dow = pd.to_datetime(s.service_date).dt.dayofweek
    s["daytype"] = np.select([dow == 6, dow == 5], ["sun", "sat"], "wkd")
    s["tod"] = tod_of(s.hour.to_numpy())
    s["split"] = split_of(s.service_date)
    s["source"] = source
    med = s.groupby(["direction", "seg"]).run_min.transform("median")
    s["run_ok"] = (s.run_min > 0) & (s.run_min <= RUN_MAX_FACTOR * med)
    s.to_parquet(RES / f"dwell_segments_{source}.parquet", index=False)
    print(f"[{source}] {len(s):,} segment traversals, {s.service_date.nunique()} days, "
          f"run_ok {s.run_ok.mean():.1%}, entry headway known {s.h.notna().mean():.1%} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return s


def load(source):
    return pd.read_parquet(RES / f"dwell_segments_{source}.parquet")


# ------------------------------------------------------------------ estimators

def usable(s):
    return s[s.run_ok & s.h.notna() & (s.h <= H_MAX)].copy()


def within(s, cell, cols=("run_min", "h", "h_up")):
    """Demean columns inside cells; drop cells with a single traversal."""
    g = s.groupby(list(cell), sort=False)
    n = g.run_min.transform("size")
    s = s[n > 1].copy()
    g = s.groupby(list(cell), sort=False)
    for c in cols:
        if c in s:
            s[c + "_w"] = s[c] - g[c].transform("mean")
    return s


def day_sums(w, iv=False):
    """Per-day sums of the slope's numerator and denominator (bootstrap by day)."""
    x = w.h_up_w if iv else w.h_w
    d = pd.DataFrame({"day": w.service_date, "num": x * w.run_min_w, "den": x * w.h_w})
    return d.groupby("day")[["num", "den"]].sum()


def slope_ci(w, iv=False, reps=1000, rng=None):
    if iv:
        w = w.dropna(subset=["h_up_w"])
    if len(w) < 30:
        return dict(n=len(w), days=w.service_date.nunique(), slope=np.nan, lo=np.nan, hi=np.nan)
    ds = day_sums(w, iv)
    rng = rng or np.random.default_rng(SEED)
    b = rng.integers(0, len(ds), (reps, len(ds)))
    boot = ds.num.to_numpy()[b].sum(1) / ds.den.to_numpy()[b].sum(1)
    return dict(n=len(w), days=len(ds), slope=ds.num.sum() / ds.den.sum(),
                lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5))


# ------------------------------------------------------------------ fits

def fit_source(source, splits):
    s = usable(load(source))
    s = s[s.split.isin(splits)]
    cell = ("direction", "seg", "hour", "service_date")
    w = within(s, cell)
    rng = np.random.default_rng(SEED)
    rows = []
    # 1. Pooled, by direction x time of day x day type: OLS-within and IV-within.
    for (direction, dt, tod), g in w.groupby(["direction", w.daytype.where(w.daytype == "wkd", "wknd"), "tod"]):
        for est, iv in (("within", False), ("within_iv", True)):
            rows.append(dict(source=source, direction=direction, daytype=dt, tod=tod, estimator=est,
                             **slope_ci(g, iv, rng=rng)))
    for direction, g in w.groupby("direction"):
        for est, iv in (("within", False), ("within_iv", True)):
            rows.append(dict(source=source, direction=direction, daytype="all", tod="all", estimator=est,
                             **slope_ci(g, iv, rng=rng)))
    pooled = pd.DataFrame(rows)

    # 2. By segment, weekday 6 am - 7 pm.
    day = w[(w.daytype == "wkd") & w.hour.between(6, 18)]
    rows = []
    for (direction, seg), g in day.groupby(["direction", "seg"]):
        r = slope_ci(g, rng=rng)
        r_iv = slope_ci(g, iv=True, rng=rng)
        rows.append(dict(source=source, direction=direction, seg=seg,
                         name=f"{TP[direction][seg][1]} -> {TP[direction][seg + 1][1]}",
                         run_med=s[(s.direction == direction) & (s.seg == seg)].run_min.median(),
                         **r, iv_slope=r_iv["slope"], iv_lo=r_iv["lo"], iv_hi=r_iv["hi"]))
    by_seg = pd.DataFrame(rows)

    # 3. By day: one slope per service day (cells as above), every hour.
    rows = []
    for (direction, d), g in w.groupby(["direction", "service_date"]):
        if len(g) >= 50:
            rows.append(dict(source=source, direction=direction, service_date=d, n=len(g),
                             daytype=g.daytype.iat[0], slope=(g.h_w * g.run_min_w).sum() / (g.h_w ** 2).sum()))
    by_day = pd.DataFrame(rows)

    # 4. Shape: mean demeaned run time by headway band (weekday daytime).
    bands = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30]
    day = day.assign(band=pd.cut(day.h, bands, right=False))
    shape = (day.groupby(["direction", "band"], observed=True)
             .agg(n=("h", "size"), h_mean=("h", "mean"), h_w=("h_w", "mean"), run_w=("run_min_w", "mean"),
                  run_w_se=("run_min_w", lambda v: v.std() / np.sqrt(len(v))))
             .reset_index().assign(source=source))
    shape["band"] = shape.band.astype(str)
    return pooled, by_seg, by_day, shape


def raw_slopes(source, splits):
    """No fixed effects: plain OLS of run time on headway by segment x time of day (for contrast)."""
    s = usable(load(source))
    s = s[s.split.isin(splits) & (s.daytype == "wkd")]
    rows = []
    for (direction, seg, tod), g in s.groupby(["direction", "seg", "tod"]):
        if len(g) > 50:
            b = np.polyfit(g.h, g.run_min, 1)[0]
            rows.append(dict(source=source, direction=direction, seg=seg, tod=tod, n=len(g), slope=b))
    return pd.DataFrame(rows)


def gain(by_seg):
    """Accumulated feedback along the route: sum of per-segment slopes."""
    return by_seg.groupby(["source", "direction"]).slope.sum()


def fit():
    t0 = time.time()
    runs = [("logger30", ["test", "gap", "live"], "logger30 Oct 24 - Dec 8"),
            ("archive", ["train"], "archive train (2024, 2025, Sep 2026)"),
            ("archive", ["tune"], "archive tune (Oct 1-23 2026)")]
    pooled, segs, days, shapes, raws = [], [], [], [], []
    for source, splits, label in runs:
        p, sg, dy, sh = fit_source(source, splits)
        for df in (p, sg, dy, sh):
            df["sample"] = label
        pooled.append(p), segs.append(sg), days.append(dy), shapes.append(sh)
        raws.append(raw_slopes(source, splits).assign(sample=label))
        print(f"  fitted {label} ({time.time() - t0:.0f}s)", flush=True)
    pooled, segs, days, shapes, raws = (pd.concat(x, ignore_index=True) for x in
                                        (pooled, segs, days, shapes, raws))
    pooled.to_csv(RES / "dwell_slopes_pooled.csv", index=False)
    segs.to_csv(RES / "dwell_slopes_by_segment.csv", index=False)
    days.to_csv(RES / "dwell_slopes_by_day.csv", index=False)
    shapes.to_csv(RES / "dwell_slopes_shape.csv", index=False)
    raws.to_csv(RES / "dwell_slopes_raw.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nPOOLED slope of run time (min) on entry headway (min), within (segment, hour, day):")
    print(pooled.round(4).to_string(index=False))
    print("\nBY SEGMENT (weekday 6-19):")
    print(segs[["sample", "direction", "seg", "name", "run_med", "n", "slope", "lo", "hi", "iv_slope",
                "iv_lo", "iv_hi"]].round(3).to_string(index=False))
    print("\nAccumulated gain (sum of segment slopes, weekday 6-19):")
    print(segs.groupby(["sample", "direction"]).slope.sum().round(3).to_string())
    print("\nBY DAY: share of days with a positive slope, and quantiles:")
    print(days.groupby(["sample", "direction"]).slope.agg(
        days="size", positive=lambda v: (v > 0).mean(), q10=lambda v: v.quantile(.1),
        median="median", q90=lambda v: v.quantile(.9)).round(3).to_string())
    print("\nSHAPE (weekday 6-19): mean within-cell run time by headway band")
    print(shapes.pivot_table(index="band", columns=["sample", "direction"], values="run_w", sort=False)
          .round(3).to_string())
    print("\nRAW (no fixed effects) weekday slopes, median over segments:")
    print(raws.groupby(["sample", "direction", "tod"]).slope.median().round(3).unstack().to_string())
    figures(pooled, segs, days, shapes)
    print(f"\ndone ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ figures

INK, INK2, GRID = "#1d2433", "#5b6478", "#d8dde6"
COL = {"logger30 Oct 24 - Dec 8": "#1baf7a", "archive train (2024, 2025, Sep 2026)": "#2a78d6",
       "archive tune (Oct 1-23 2026)": "#eb6834"}


def figures(pooled, segs, days, shapes):
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    # Shape: demeaned run time vs headway band.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, direction in zip(axes, ["West", "East"]):
        ax.axhline(0, color=GRID, lw=1)
        for sample, color in COL.items():
            d = shapes[(shapes["sample"] == sample) & (shapes.direction == direction)]
            ax.errorbar(d.h_mean, d.run_w * 60, yerr=1.96 * d.run_w_se * 60, color=color, marker="o", ms=4,
                        lw=1.8, capsize=2, label=sample)
        ax.set_title(f"{direction}bound", loc="left", color=INK)
        ax.set_xlabel("Headway when the bus entered the segment (min)")
        ax.set_xlim(0, 22)
    axes[0].set_ylabel("Run time vs other buses, same\nsegment, hour and day (seconds)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Half-mile run time grows with the bus's headway: the footprint of waiting passengers",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.text(0.01, 0.01, "Weekdays 6 am - 7 pm. Run time and headway demeaned within segment x hour x day; "
             "bars 95%.", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(FIG / "dwell_shape.png", dpi=160)
    plt.close(fig)

    # Slopes by segment.
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    for ax, direction in zip(axes, ["West", "East"]):
        ax.axhline(0, color=GRID, lw=1)
        for j, (sample, color) in enumerate(COL.items()):
            d = segs[(segs["sample"] == sample) & (segs.direction == direction)].sort_values("seg")
            x = d.seg + (j - 1) * 0.22
            ax.errorbar(x, d.slope * 60, yerr=[(d.slope - d.lo) * 60, (d.hi - d.slope) * 60], fmt="o",
                        color=color, ms=4, capsize=2, label=sample)
        d = segs[(segs["sample"] == list(COL)[1]) & (segs.direction == direction)].sort_values("seg")
        ax.set_xticks(d.seg)
        ax.set_xticklabels([n.split(" -> ")[0] for n in d.name], rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{direction}bound: seconds of extra run time per extra minute of headway, by segment",
                     loc="left", color=INK, fontsize=11)
        ax.set_ylabel("seconds / minute")
    axes[0].legend(frameon=False, fontsize=9, ncol=3)
    fig.text(0.01, 0.01, "Weekdays 6 am - 7 pm; within-cell slope; bars: 95% whole-day bootstrap. Segment "
             "labels give the start stop.", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "dwell_slopes_by_segment.png", dpi=160)
    plt.close(fig)

    # Day-to-day stability.
    fig, ax = plt.subplots(figsize=(9, 4.6))
    groups = [(s, d) for s in COL for d in ["West", "East"]]
    data = [days[(days["sample"] == s) & (days.direction == d)].slope * 60 for s, d in groups]
    ax.axhline(0, color=GRID, lw=1)
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True)
    for patch, (s, _) in zip(bp["boxes"], groups):
        patch.set_facecolor(COL[s])
        patch.set_alpha(0.6)
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels([f"{s.split(' (')[0].split(' Oct')[0]}\n{d}" for s, d in groups], fontsize=8)
    ax.set_ylabel("seconds / minute of headway")
    ax.set_title("One slope per service day (all segments and hours)", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "dwell_slopes_by_day.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ confounding checks

def leaders(source):
    """For each traversal, the run time of the bus ahead (the one that set this bus's
    headway at the start stop) on the PREVIOUS segment. The leader's own pace moves the
    follower's headway, but has nothing to do with the follower's driver or vehicle."""
    s = load(source)
    stops = [st for d in TP.values() for st, _ in d]
    h = pq.read_table(D / f"headways_{source}_79.parquet",
                      columns=["trip", "direction", "stpid", "prev_vid", "prev_arr_utc"],
                      filters=[("stpid", "in", stops)]).to_pandas()
    frames = []
    for direction, tps in TP.items():
        idx = {st: k for k, (st, _) in enumerate(tps)}
        x = h[(h.direction == direction) & h.stpid.isin(idx)].copy()
        x["seg"] = x.stpid.map(idx).astype("int16")
        frames.append(x.drop(columns="stpid").drop_duplicates(["trip", "seg"]))
    h = pd.concat(frames, ignore_index=True)
    s = s.merge(h, on=["trip", "direction", "seg"], how="left")
    # The leader's traversal of segment k-1 ends at its arrival at stop k.
    lead = s[["direction", "seg", "vid", "entry_utc", "run_min"]].copy()
    lead["exit_utc"] = lead.entry_utc + pd.to_timedelta(lead.run_min, unit="m")
    lead = lead.assign(seg=lead.seg + 1).rename(columns={"vid": "prev_vid", "run_min": "lead_prev_run"})
    lead = lead.dropna(subset=["exit_utc"]).sort_values("exit_utc")
    s = s.dropna(subset=["prev_arr_utc"]).sort_values("prev_arr_utc")
    s = pd.merge_asof(s, lead[["direction", "seg", "prev_vid", "exit_utc", "lead_prev_run"]],
                      left_on="prev_arr_utc", right_on="exit_utc", by=["direction", "seg", "prev_vid"],
                      direction="nearest", tolerance=pd.Timedelta("2s"))
    own = s[["trip", "seg", "run_min"]].rename(columns={"run_min": "own_prev_run"}).assign(seg=lambda d: d.seg + 1)
    return s.merge(own, on=["trip", "seg"], how="left")


def checks():
    """Is the slope passengers, or slow buses that stay slow?"""
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows, noise = [], []
    for source, splits, label in [("logger30", ["test", "gap", "live"], "logger30"),
                                  ("archive", ["train"], "archive train")]:
        s = leaders(source)
        s = usable(s)
        s = s[s.split.isin(splits)]
        cell = ["direction", "seg", "hour", "service_date"]
        w = within(s, cell, cols=("run_min", "h", "h_up", "lead_prev_run", "own_prev_run"))
        for direction, g in w.groupby("direction"):
            base = dict(sample=label, direction=direction)
            rows.append(dict(base, estimator="within OLS", **slope_ci(g, rng=rng)))
            # Control for the bus's own pace on the previous segment (persistent slowness).
            gg = g.dropna(subset=["own_prev_run_w"])
            X = np.c_[gg.h_w, gg.own_prev_run_w]
            coef = np.linalg.lstsq(X, gg.run_min_w.to_numpy(), rcond=None)[0]
            days = gg.service_date.to_numpy()
            uniq, inv = np.unique(days, return_inverse=True)
            xtx = np.stack([np.bincount(inv, X[:, i] * X[:, j]) for i in range(2) for j in range(2)], 1)
            xty = np.stack([np.bincount(inv, X[:, i] * gg.run_min_w.to_numpy()) for i in range(2)], 1)
            boot = []
            for _ in range(500):
                b = rng.integers(0, len(uniq), len(uniq))
                A = xtx[b].sum(0).reshape(2, 2)
                boot.append(np.linalg.solve(A, xty[b].sum(0))[0])
            rows.append(dict(base, estimator="within OLS + own previous run", n=len(gg), days=len(uniq),
                             slope=coef[0], lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5)))
            # Instrument the headway with the leader's run time on the previous segment.
            gl = g.dropna(subset=["lead_prev_run_w"]).assign(h_up_w=lambda d: d.lead_prev_run_w)
            rows.append(dict(base, estimator="within IV: leader's previous run", **slope_ci(gl, iv=True, rng=rng)))
            first = np.polyfit(gl.lead_prev_run_w, gl.h_w, 1)[0]
            rows[-1]["first_stage"] = first
        # Noise: size, persistence along a trip, and how much consecutive buses share.
        r = w[["trip", "direction", "seg", "service_date", "hour", "entry_utc", "run_min_w", "prev_vid"]].copy()
        nxt = r.rename(columns={"run_min_w": "r_next"})[["trip", "seg", "r_next"]].assign(seg=lambda d: d.seg - 1)
        rr = r.merge(nxt, on=["trip", "seg"], how="left")
        lead = r[["direction", "seg", "service_date", "hour", "entry_utc", "run_min_w"]].sort_values("entry_utc")
        pair = r.sort_values("entry_utc").groupby(["direction", "seg", "service_date"]).run_min_w.shift()
        r = r.sort_values("entry_utc").assign(r_lead=pair)
        noise.append(dict(sample=label, sd_within=w.run_min_w.std(),
                          sd_raw_by_cell_median=s.groupby(["direction", "seg", "hour"]).run_min.std().median(),
                          corr_along_trip=rr[["run_min_w", "r_next"]].corr().iloc[0, 1],
                          corr_consecutive_buses=r[["run_min_w", "r_lead"]].corr().iloc[0, 1]))
        print(f"  checks {label} ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RES / "dwell_slopes_checks.csv", index=False)
    nz = pd.DataFrame(noise)
    nz.to_csv(RES / "dwell_noise.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    print(nz.round(3).to_string(index=False))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("segments", "all"):
        for src in ("logger30", "archive"):
            segments(src)
    if step in ("fit", "all"):
        fit()
    if step in ("checks", "all"):
        checks()
