"""
Average wait at 79th & Halsted, weekdays 3-7 pm: as the buses ran (30-s logger) vs the timetable.

A rider who shows up at a random moment waits, on average, E[h^2] / (2 E[h]) = (mean gap / 2)(1 + CV^2)
for gaps h between buses: long gaps cover more minutes, so more riders land in them. Fine for frequent
service like route 79 at rush hour, where riders don't time their arrival.

  as run      logger headways (data/derived/headways_logger30_79.parquet), Oct 24 - Dec 8, weekdays
              3-7 pm, Thanksgiving out
  timetable   GTFS (data/gtfs/cta_gtfs_2026-10-26.zip), Wednesday Nov 4, arrivals 3-7 pm at the stop
  even        the buses that came, evenly spaced: mean gap / 2

Descriptive, for the paper's motivation; nothing frozen is read or changed beyond these inputs.
Writes results/wait_time_halsted.csv.

Run from the project root: python -m analysis.context.wait_time
                           python -m analysis.context.wait_time restored   (dropped trips put back, H13)
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401


STOPS = {("East", "2762"): "79th & Halsted (eastbound)", ("West", "17349"): "79th & Halsted (westbound)"}
DAY, WEEKDAY = "20261104", "wednesday"


def wait(h):
    h = np.asarray(h, float)
    return (h ** 2).mean() / (2 * h.mean())


def timetable_gaps():
    z = zipfile.ZipFile(path("gtfs_current"))
    read = lambda name, **kw: pd.read_csv(z.open(name), dtype=str, **kw)
    trips = read("trips.txt")
    cal, cdt = read("calendar.txt"), read("calendar_dates.txt")
    on = set(cal[(cal.start_date <= DAY) & (cal.end_date >= DAY) & (cal[WEEKDAY] == "1")].service_id)
    on |= set(cdt[(cdt.date == DAY) & (cdt.exception_type == "1")].service_id)
    on -= set(cdt[(cdt.date == DAY) & (cdt.exception_type == "2")].service_id)
    ids = set(trips[(trips.route_id == "79") & trips.service_id.isin(on)].trip_id)
    want = {sid for _, sid in STOPS}
    parts = []
    for ch in read("stop_times.txt", usecols=["trip_id", "stop_id", "arrival_time"], chunksize=2_000_000):
        parts.append(ch[ch.trip_id.isin(ids) & ch.stop_id.isin(want)])
    st = pd.concat(parts)
    hms = st.arrival_time.str.split(":", expand=True).astype(int)
    st["sec"] = hms[0] * 3600 + hms[1] * 60 + hms[2]
    out = {}
    for sid in want:
        x = np.sort(st[(st.stop_id == sid) & (st.sec >= 15 * 3600) & (st.sec < 19 * 3600)].sec.values)
        out[sid] = np.diff(x) / 60
    return out


def window(lg):
    """Weekdays 3-7 pm (hours 15-18, i.e. 3:00-6:59), Thanksgiving out."""
    lg = lg[(lg.arr_local.dt.dayofweek < 5) & lg.arr_local.dt.hour.between(15, 18)]
    return lg[lg.arr_local.dt.strftime("%Y-%m-%d") != "2026-11-26"]                 # Thanksgiving


def summarize(lg, sched, extra=None):
    rows = []
    for (direction, sid), name in STOPS.items():
        x = lg[(lg.direction == direction) & (lg.stpid == sid)]
        h = x[x.headway_valid].headway_min.astype(float).values
        s = sched[sid]
        row = {
            "stop": name, "stpid": sid, "days": x.service_date.nunique(),
            "buses_per_day_seen": round(x.groupby("service_date").size().mean(), 1),
            "buses_per_day_timetable": len(s) + 1,
            "gap_mean_min": round(h.mean(), 2), "gap_cv": round(h.std() / h.mean(), 2),
            "share_gaps_under_2min": round((h < 2).mean(), 3),
            "wait_as_run_min": round(wait(h), 2),
            "timetable_gap_mean_min": round(s.mean(), 2), "timetable_gap_cv": round(s.std() / s.mean(), 2),
            "wait_timetable_min": round(wait(s), 2),
            "wait_same_buses_even_min": round(h.mean() / 2, 2),
        }
        if extra is not None:
            row.update(extra(x))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    lg = pd.read_parquet(path("data") / "derived/headways_logger30_79.parquet",
                         columns=["direction", "stpid", "arr_local", "service_date", "headway_min", "headway_valid"])
    lg["stpid"] = lg.stpid.astype(str)
    out = summarize(window(lg), timetable_gaps())
    out.to_csv(path("results") / "wait_time_halsted.csv", index=False)
    print(out.T.to_string())


def restored():
    """The same table with the trips the parser dropped put back (decision H13: parse_arrivals.py
    drops a whole trip after one backward jump of more than 300 ft, mostly in the lakefront loop
    after the last stop, so a dropped bus merges two gaps into one and inflates the wait).
    Dropped trips are re-interpolated by ops_missing.restored_arrivals(): the parser's own rule
    without the drop. Headway validity follows ops_missing.target_headways(), which repeats
    build_dataset's rules. Writes results/wait_time_halsted_restored.csv; the frozen files and
    results/wait_time_halsted.csv are not touched."""
    sys.dont_write_bytecode = True
    from analysis.context import ops_missing as OM
    sp = pd.read_csv(path("data") / "derived/stop_pdist_79.csv", dtype={"pid": str, "stpid": str})
    p, tr = OM.parser_trips(sp)
    ids = [sid for _, sid in STOPS]
    ra = OM.restored_arrivals(p, tr, sp, ids)
    h = pd.read_parquet(path("data") / "derived/headways_logger30_79.parquet",
                        columns=["vid", "pid", "tatripid", "direction", "stpid", "arr_utc"])
    h["stpid"] = h.stpid.astype(str)
    t_all = h.arr_utc.astype("int64").to_numpy() / 1e9
    t_ra = ra.arr_utc.astype("int64").to_numpy() / 1e9
    cols = ["vid", "pid", "tatripid", "direction", "stpid", "arr_utc", "restored"]
    orig = h[h.stpid.isin(ids)].assign(restored=False)[cols]

    def frame(arr, times):
        a = OM.target_headways(times, arr)
        a["arr_local"] = a.arr_utc.dt.tz_convert("America/Chicago")
        a["service_date"] = (a.arr_local - pd.Timedelta(hours=3)).dt.date      # parser's 3 am day break
        return window(a)

    sched = timetable_gaps()
    added = lambda x: {"buses_per_day_restored": round(x.restored.sum() / x.service_date.nunique(), 1)}
    check = summarize(frame(orig.copy(), t_all), sched)          # nothing put back: must match the old table
    out = summarize(frame(pd.concat([orig, ra[cols]], ignore_index=True), np.concatenate([t_all, t_ra])),
                    sched, extra=added)
    out.to_csv(path("results") / "wait_time_halsted_restored.csv", index=False)
    print("== check: nothing put back (should match results/wait_time_halsted.csv)")
    print(check.T.to_string())
    print("== dropped trips put back")
    print(out.T.to_string())


if __name__ == "__main__":
    restored() if sys.argv[1:] == ["restored"] else main()
