"""
Numbers behind QA.md that no other script makes: questions that kept coming up, answered from the data.

  ten_minute  how often riders wait more than 10 minutes (30-s logger, Nov 3 - Dec 7, the numbers
              given at the talk)
  day_types   bunched share in the replay on weekdays, Saturdays and Sundays, and on Thanksgiving
  morning     does a bad morning predict a bad afternoon? (archive weekdays)
  vehicles    do particular buses bunch more than their runs predict, from one 4-week (or 1-week) window to the next?
  games       route 79 around Bears, Bulls, Blackhawks and White Sox home games
              (results/game_schedule.csv)
  swaps       how often a scheduled block of work, or a single trip, changes bus (archive, every
              5th day)

Descriptive and after the fact; nothing frozen is read or changed. Writes results/qa_numbers.md.

Run from the project root: python -m analysis.context.qa_numbers
Refresh the game schedule:  python -m analysis.context.qa_numbers schedules
  (ESPN's and MLB's public schedule feeds. ESPN's is unofficial and may move; the saved CSV is the
  one the numbers in QA.md came from.)
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, path, user_agent  # noqa: E402


D = path("data") / "derived"
OUT = path("results") / "qa_numbers.md"
SCHEDULE = path("results") / "game_schedule.csv"
THANKSGIVING = "2026-11-26"
LIVE = ("2026-11-03", "2026-12-07")
HOME = {"Bears": "Soldier Field", "Bulls": "United Center", "Blackhawks": "United Center",
        "WhiteSox": "Rate Field"}                     # "Rate Field" also matches "Guaranteed Rate Field"
WINDOW_H = (2.5, 5.0)                                 # hours before and after the start time
SEED = 0


def headways(name, cols):
    h = pd.read_parquet(D / name, columns=cols + ["headway_valid"])
    h = h[h.headway_valid].drop(columns="headway_valid").copy()
    h["t"] = pd.to_datetime(h.arr_local)
    if getattr(h.t.dt, "tz", None) is not None:
        h["t"] = h.t.dt.tz_localize(None)
    h["day"] = pd.to_datetime(h.service_date).dt.normalize()
    h["hour"] = h.t.dt.hour
    h["yr"] = h.day.dt.year
    return h


def boot_mean(x, reps=2000, seed=SEED):
    """95% interval for the mean of per-day values, resampling days."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = rng.choice(x, size=(reps, len(x)), replace=True).mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def ten_minute():
    h = headways("headways_logger30_79.parquet", ["stop_name", "direction", "arr_local", "service_date", "headway_min"])
    h = h[(h.day >= LIVE[0]) & (h.day <= LIVE[1])]
    wd = h.t.dt.dayofweek < 5

    def row(label, x):
        g = x.headway_min
        return (f"| {label} | {len(g):,} | {(g > 10).mean():.1%} | {g[g > 10].sum() / g.sum():.0%} | "
                f"{(g - 10).clip(lower=0).sum() / g.sum():.0%} |")

    return ["## Waits over 10 minutes", "",
            f"30-s logger, {LIVE[0]} to {LIVE[1]}, weekdays (Thanksgiving included, as at the talk). A rider",
            "arriving at a random moment lands in a gap with probability proportional to its length and then",
            "waits a uniform share of it.", "",
            "| window | gaps | gaps over 10 min | riders landing in one | riders waiting over 10 min |",
            "|---|---|---|---|---|",
            row("all stops, 6 am - 8 pm", h[wd & h.hour.between(6, 19)]),
            row("Halsted, both directions, 3 - 7 pm", h[wd & h.hour.between(15, 18) & h.stop_name.str.contains("Halsted")]),
            ""]


def day_types():
    f = pd.read_parquet(path("forecasts") / "forecasts_live_cal.parquet", columns=["service_date", "bunched"])
    d = pd.to_datetime(f.service_date)
    f["type"] = np.select([d.dt.dayofweek < 5, d.dt.dayofweek == 5], ["weekday", "Saturday"], "Sunday")
    rows = [f"| {k} | {len(g):,} | {g.service_date.nunique()} | {g.bunched.mean():.1%} |"
            for k, g in f.groupby("type")]
    tg = f[d.dt.strftime("%Y-%m-%d") == THANKSGIVING]
    rows.append(f"| Thanksgiving ({THANKSGIVING}, CTA ran Sunday service) | {len(tg):,} | 1 | {tg.bunched.mean():.1%} |")
    return ["## Bunching by day type, replay weeks", "",
            "All leads pooled. Every model sorted days by day of week only, so Thanksgiving counts as a weekday",
            "in the weekday row.", "",
            "| days | cases | service days | bunched |", "|---|---|---|---|", *rows, ""]


def archive_weekdays():
    h = headways("headways_archive_79.parquet", ["vid", "direction", "stop_seq", "arr_local", "service_date", "bunched"])
    return h[h.day.dt.dayofweek < 5].copy()


def morning(w):
    am = w[w.hour.between(7, 9)].groupby("day").bunched.mean()
    pm = w[w.hour.between(15, 18)].groupby("day").bunched.mean()
    j = pd.concat([am.rename("am"), pm.rename("pm")], axis=1).dropna()
    j["yr"] = j.index.year
    for c in ("am", "pm"):
        j[c + "_d"] = j[c] - j.groupby("yr")[c].transform("mean")      # within-year, so a better year isn't a pattern
    lo, hi = j.am_d.quantile([0.25, 0.75])
    by_year = ", ".join(f"{y}: {g.am.corr(g.pm):.2f} ({len(g)} days)" for y, g in j.groupby("yr"))
    return ["## Does a bad morning predict a bad afternoon?", "",
            f"Archive weekdays: {len(j)}. Morning = 7-10 am, afternoon = 3-7 pm, bunched share per day.", "",
            f"- Correlation, within each year: {j.am_d.corr(j.pm_d):.2f} (by year: {by_year}).",
            f"- Afternoon after the best-quartile mornings: {j[j.am_d <= lo].pm_d.mean():+.1%} vs that year's mean;"
            f" after the worst-quartile mornings: {j[j.am_d >= hi].pm_d.mean():+.1%}. Average afternoon: {j.pm.mean():.1%}.",
            ""]


def vehicles(w):
    """Does a bus that bunched more than expected in one window do so in the next? Windows run
    consecutively within each source and year: 4 weeks (buses with 200+ arrivals in both) and 1 week
    (60+). Expected = the weekday rate for that source and year at the arrival's hour, direction and stop."""
    lg = headways("headways_logger30_79.parquet", ["vid", "direction", "stop_seq", "arr_local", "service_date", "bunched"])
    h = pd.concat([w.assign(src="archive"), lg[lg.day.dt.dayofweek < 5].assign(src="logger")], ignore_index=True)
    h["excess"] = h.bunched - h.groupby(["src", "yr", "hour", "direction", "stop_seq"]).bunched.transform("mean")

    def carry(days, min_n):
        rs = []
        for _, g in h.groupby(["src", "yr"]):
            g = g.assign(block=(g.day - g.day.min()).dt.days // days)
            v = g.groupby(["vid", "block"]).excess.agg(["size", "mean"]).reset_index()
            p = v[v["size"] >= min_n].pivot(index="vid", columns="block", values="mean")
            for b in p.columns:
                if b + 1 in p.columns:
                    q = p[[b, b + 1]].dropna()
                    if len(q) >= 20:
                        rs.append((len(q), q[b].corr(q[b + 1])))
        n, r = np.array(rs).T
        return f"median {np.median(r):+.2f}, range {r.min():+.2f} to {r.max():+.2f}, over {len(r)} window pairs (about {int(np.median(n))} buses each)"

    allv = h[h.src == "archive"].groupby("vid").excess.agg(["size", "mean"])
    allv = allv[allv["size"] >= 500]["mean"]
    return ["## Do particular buses bunch more?", "",
            "A bus's excess is its bunched share minus the weekday rate at the same hour, direction and stop",
            "(same source and year). Correlation of each bus's excess with its excess in the next window:", "",
            f"- 4-week windows: {carry(28, 200)}.",
            f"- 1-week windows: {carry(7, 60)}.",
            f"- Spread of excess across buses (archive, 500+ arrivals, {len(allv)} buses): middle 90% from"
            f" {np.percentile(allv, 5):+.1%} to {np.percentile(allv, 95):+.1%}.", ""]


def games():
    ev = pd.read_csv(SCHEDULE, parse_dates=["start_local"])
    parts = []
    for src, f in (("archive", "headways_archive_79.parquet"), ("logger", "headways_logger30_79.parquet")):
        parts.append(headways(f, ["arr_local", "service_date", "bunched"]).assign(src=src))
    h = pd.concat(parts, ignore_index=True)
    dow = h.day.dt.dayofweek
    h["dtype"] = np.select([dow < 5, dow == 5], ["weekday", "Saturday"], "Sunday")
    ev = ev[(ev.start_local >= h.day.min()) & (ev.start_local <= h.day.max() + pd.Timedelta(days=1))]
    h["team"] = ""
    for r in ev.itertuples():
        m = h.t.between(r.start_local - pd.Timedelta(hours=WINDOW_H[0]), r.start_local + pd.Timedelta(hours=WINDOW_H[1]))
        h.loc[m, "team"] = r.team
    game_days = set(h.loc[h.team != "", "day"])
    keys = ["src", "yr", "dtype", "hour"]
    base = h[~h.day.isin(game_days)].groupby(keys).bunched.mean().rename("expected")
    x = h[h.team != ""].join(base, on=keys).dropna(subset=["expected"])
    x["excess"] = x.bunched - x.expected
    rows = []
    for i, (team, g) in enumerate(list(x.groupby("team")) + [("all", x)]):
        per = g.groupby("day").agg(excess=("excess", "mean"), expected=("expected", "mean"))
        lo, hi = boot_mean(per.excess, seed=SEED + i)
        rows.append(f"| {team} | {len(per)} | {per.expected.mean():.1%} | {per.excess.mean():+.1%} | [{lo:+.1%}, {hi:+.1%}] |")
    return ["## Route 79 around home games", "",
            f"Home games at Soldier Field, the United Center and Rate Field inside the data ({h.day.min():%Y-%m-%d} to"
            f" {h.day.max():%Y-%m-%d}; archive and logger). Window: {WINDOW_H[0]} h before the start to {WINDOW_H[1]} h after.",
            "Compared with the same hours on non-game days of the same year, source and day type (weekday,",
            "Saturday, Sunday). Interval: 95%, resampling game days.", "",
            "| team | game days | usual rate | difference | 95% interval |", "|---|---|---|---|---|", *rows, ""]


def swaps():
    files = sorted(path("archive").glob("*.csv.gz"))[::5]
    parts = []
    for f in files:
        d = pd.read_csv(f, usecols=lambda c: c in {"vid", "rt", "tatripid", "tablockid"}, dtype=str)
        parts.append(d[d.rt == CFG["project"]["route"]].assign(day=f.name[:10]))
    a = pd.concat(parts)
    blk = a.groupby(["day", "tablockid"]).vid.nunique()
    trp = a.groupby(["day", "tatripid"]).vid.nunique()
    veh = a.groupby(["day", "vid"]).tablockid.nunique()
    return ["## Bus swaps (block IDs)", "",
            f"Every CTA position carries tablockid, the scheduled block of work the bus is on. Archive, every 5th",
            f"day ({a.day.nunique()} days). A first look: not separated into planned changeovers, mid-route",
            "replacements and tracker glitches.", "",
            f"- Block-days run by more than one bus: {(blk > 1).mean():.0%} of {len(blk):,}.",
            f"- Bus-days on more than one block: {(veh > 1).mean():.0%} of {len(veh):,}.",
            f"- Trips that show more than one bus: {(trp > 1).mean():.1%} of {len(trp):,}.", ""]


def schedules():
    def get(url):
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=user_agent())
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.load(r)
            except Exception as e:                                       # noqa: BLE001
                print("retry", url, e)
                time.sleep(3)
        raise RuntimeError(url)

    rows = []
    espn = [("Bears", "football/nfl", [2024, 2025, 2026], [2, 3]),
            ("Bulls", "basketball/nba", [2025, 2026, 2027], [2]),
            ("Blackhawks", "hockey/nhl", [2025, 2026, 2027], [2])]
    for team, sport, seasons, types in espn:
        for s in seasons:
            for st in types:
                d = get(f"https://site.api.espn.com/apis/site/v2/sports/{sport}/teams/chi/schedule?season={s}&seasontype={st}")
                for e in d.get("events", []):
                    c = e["competitions"][0]
                    rows.append((team, c.get("venue", {}).get("fullName", ""), e["date"], "ESPN"))
    for s in (2024, 2025, 2026):
        d = get(f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&teamId=145&season={s}&gameType=R,F,D,L,W")
        for day in d["dates"]:
            for g in day["games"]:
                if g["teams"]["home"]["team"]["id"] == 145:
                    rows.append(("WhiteSox", g["venue"]["name"], g["gameDate"], "MLB Stats API"))
    ev = pd.DataFrame(rows, columns=["team", "venue", "start_utc", "source"])
    ev = ev[[HOME[t] in v for t, v in zip(ev.team, ev.venue)]].copy()
    ev["start_local"] = (pd.to_datetime(ev.start_utc, utc=True, format="ISO8601")
                         .dt.tz_convert("America/Chicago").dt.tz_localize(None))
    ev = ev.drop_duplicates(["team", "start_local"]).sort_values(["start_local", "team"])
    ev[["team", "venue", "start_local", "source"]].to_csv(SCHEDULE, index=False)
    print(f"wrote {SCHEDULE.relative_to(path('results').parent)}: {ev.groupby('team').size().to_dict()}")


def main():
    w = archive_weekdays()
    lines = ["# Numbers behind QA.md", "",
             "Generated by analysis/context/qa_numbers.py. Descriptive and after the fact: none of this was",
             "declared before the results, and no model reads it.", ""]
    lines += ten_minute() + day_types() + morning(w) + vehicles(w) + games() + swaps()
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    schedules() if sys.argv[1:] == ["schedules"] else main()
