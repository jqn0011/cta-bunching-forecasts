"""
Steps 2-4 of the model plan: event definition, inputs, forecast cases.

    python -m analysis.data.build_dataset headways   # headways + bunching labels at each stop
    python -m analysis.data.build_dataset schedule   # scheduled headway per date/stop/hour (GTFS)
    python -m analysis.data.build_dataset weather    # Midway hourly observations (IEM ASOS)
    python -m analysis.data.build_dataset cases      # one row per forecast case
    python -m analysis.data.build_dataset all

Forecast case: at issue time t, for a bus upstream of target stop S, will this
bus arrive bunched at S? Rules that keep it honest:

  * Issue times are the END of a 5-minute slot, so every ping in the slot is
    known by then.
  * An interpolated arrival isn't known until the ping after the stop. Only
    arrivals with arr_utc + bracket_s <= t count as known at t.
  * Lead time is the EXPECTED travel time (median profile from the train split
    only), never the realized one, which would leak the outcome.
  * Weather is the latest observation at or before t.
  * Crashes are not a feature: the portal publishes them later, so they aren't
    available live. They stay a post-hoc diagnostic.
  * Nothing issued on or after CUTOFF enters this dataset.

Output: ../data/derived/{headways_<src>_79, schedule_79, weather_mdw, cases_79}.parquet
"""

import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, leads, path  # noqa: E402,F401


DATA = path("data")
OUT = DATA / "derived"
TZ = CFG["project"]["timezone"]
ROUTE = CFG["project"]["route"]

CUTOFF = pd.Timestamp(CFG["forecast"]["freeze_cutoff"], tz=TZ)
BUNCH_MIN = CFG["event"]["bunch_min"]            # primary event: headway under 2 minutes
REL_FRACTION = CFG["event"]["rel_fraction"]      # check: headway under 1/3 of the scheduled headway
MAX_HEADWAY_MIN = CFG["event"]["max_headway_min"]  # longer "headways" are service breaks
OUTAGE_MIN = CFG["event"]["outage_min"]          # no route pings this long = scraper/logger outage
SLOT = "5min"

# The 10 stops with logged CTA predictions, so the benchmark covers every target.
TARGETS = CFG["project"]["target_stops"]
# Bucket name -> expected-travel-time window in minutes.
LEADS = leads()

_TUNE, _TEST = CFG["forecast"]["tune"], CFG["forecast"]["test"]
SPLITS = [("train", None, _TUNE[0]), ("tune", *_TUNE), ("test", *_TEST)]


def split_of(local_times):
    s = pd.Series("train", index=local_times.index, dtype=object)
    d = local_times.dt.strftime("%Y-%m-%d")
    # Splits go by local calendar date, not service day (known issue: see analysis/README.md).
    s[(d >= _TUNE[0]) & (d < _TUNE[1])] = "tune"
    s[(d >= _TEST[0]) & (d < _TEST[1])] = "test"
    return s


# ------------------------------------------------------------- step 2: event

def headways(source):
    a = pd.read_parquet(OUT / f"arrivals_{source}_{ROUTE}.parquet")
    a = a.sort_values(["stpid", "direction", "arr_utc"]).reset_index(drop=True)
    g = a.groupby(["stpid", "direction"], sort=False)
    a["prev_vid"] = g.vid.shift()
    a["prev_des"] = g.des.shift()
    a["prev_arr_utc"] = g.arr_utc.shift()
    a["headway_min"] = (a.arr_utc - a.prev_arr_utc).dt.total_seconds() / 60

    # A headway across a data outage isn't real: the bus in between went unseen.
    t = np.sort(a.arr_utc.astype("int64").to_numpy()) / 1e9
    big = np.diff(t) > OUTAGE_MIN * 60
    out_start = t[:-1][big]
    prev = a.prev_arr_utc.astype("int64").to_numpy() / 1e9
    cur = a.arr_utc.astype("int64").to_numpy() / 1e9
    crosses = np.searchsorted(out_start, cur) > np.searchsorted(out_start, prev)
    a["headway_valid"] = (a.headway_min > 0) & (a.headway_min <= MAX_HEADWAY_MIN) \
        & a.prev_vid.notna() & (a.prev_vid != a.vid) & ~crosses
    a["bunched"] = a.headway_valid & (a.headway_min < BUNCH_MIN)

    f = OUT / f"headways_{source}_{ROUTE}.parquet"
    a.to_parquet(f, index=False)
    v = a[a.headway_valid]
    print(f"[{source}] {len(a):,} arrivals, {len(v):,} valid headways "
          f"({1 - len(v) / len(a):.1%} excluded), bunched {v.bunched.mean():.1%}, "
          f"median {v.headway_min.median():.1f} min -> {f.name}")


# ------------------------------------------------------------- step 3: inputs

def schedule():
    versions = pd.read_csv(DATA / "gtfs/history/versions.csv", dtype=str).dropna(subset=["file"])
    versions["fetched"] = versions.fetched_at.str[:10]
    versions = versions.sort_values("fetched").drop_duplicates("file", keep="last")
    dates = pd.date_range("2024-09-30", "2026-11-30").strftime("%Y-%m-%d")
    wanted = set(pd.read_csv(DATA / "calendar/calendar.csv", dtype=str).date)
    rows, loaded = [], {}
    for day in sorted(d for d in dates if d in wanted):
        cover = versions[(versions.earliest_calendar_date <= day)
                         & (versions.latest_calendar_date >= day)]
        if cover.empty:
            continue
        # The version in effect: newest one published by that date, else the oldest cover.
        known = cover[cover.fetched <= day]
        v = (known.iloc[-1] if len(known) else cover.iloc[0])
        if v.file not in loaded:
            loaded[v.file] = load_version(DATA / "gtfs/history" / v.file)
            print("loaded", v.file[:10], "published", v.fetched, flush=True)
        st, cal, exc = loaded[v.file]
        ts = pd.Timestamp(day)
        col = ts.day_name().lower()
        ymd = ts.strftime("%Y%m%d")
        active = set(cal[(cal.start_date <= ymd) & (cal.end_date >= ymd) & (cal[col] == "1")].service_id)
        e = exc[exc.date == ymd]
        active |= set(e[e.exception_type == "1"].service_id)
        active -= set(e[e.exception_type == "2"].service_id)
        d = st[st.service_id.isin(active)]
        if d.empty:
            continue
        rows.append(d.groupby(["stop_id", "hour"]).secs.apply(median_gap).rename("sched_headway_min")
                    .reset_index().assign(service_date=day, gtfs=v.file[:10]))
    out = pd.concat(rows, ignore_index=True).rename(columns={"stop_id": "stpid"})
    out = out.dropna(subset=["sched_headway_min"])
    out.to_parquet(OUT / f"schedule_{ROUTE}.parquet", index=False)
    print(f"schedule: {len(out):,} rows, {out.service_date.nunique()} dates, "
          f"{out.gtfs.nunique()} versions used; median scheduled headway "
          f"{out.sched_headway_min.median():.1f} min")


def median_gap(secs):
    s = np.sort(secs.to_numpy())
    return np.median(np.diff(s)) / 60 if len(s) > 1 else np.nan


def load_version(path):
    z = zipfile.ZipFile(path)
    trips = pd.read_csv(z.open("trips.txt"), dtype=str)
    trips = trips[trips.route_id == ROUTE][["trip_id", "service_id"]]
    keep = set(trips.trip_id)
    st = pd.concat(c[c.trip_id.isin(keep)] for c in pd.read_csv(
        z.open("stop_times.txt"), dtype=str,
        usecols=["trip_id", "arrival_time", "stop_id"], chunksize=500_000))
    hms = st.arrival_time.str.strip().str.split(":", expand=True).astype(int)
    st["secs"] = hms[0] * 3600 + hms[1] * 60 + hms[2]
    st["hour"] = hms[0] % 24
    st = st.merge(trips, on="trip_id")[["service_id", "stop_id", "hour", "secs"]]
    cal = pd.read_csv(z.open("calendar.txt"), dtype=str)
    exc = pd.read_csv(z.open("calendar_dates.txt"), dtype=str)
    return st, cal, exc


def weather():
    frames = []
    for a, b in [("2024-09-30", "2024-12-16"), ("2025-09-30", "2025-12-16"),
                 ("2026-08-31", "2026-10-31")]:
        y1, m1, d1 = a.split("-")
        y2, m2, d2 = b.split("-")
        q = [("station", "MDW"), ("data", "tmpf"), ("data", "sknt"), ("data", "vsby"),
             ("data", "p01i"), ("data", "wxcodes"), ("year1", y1), ("month1", int(m1)),
             ("day1", int(d1)), ("year2", y2), ("month2", int(m2)), ("day2", int(d2)),
             ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"),
             ("missing", "null"), ("trace", "0.0001"), ("report_type", "3"), ("report_type", "4")]
        url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + urllib.parse.urlencode(q)
        req = urllib.request.Request(url, headers={"User-Agent": "ece5694-project2/1.0"})
        with urllib.request.urlopen(req, timeout=180) as r:
            frames.append(pd.read_csv(r, na_values="null"))
    w = pd.concat(frames, ignore_index=True)
    w["t_utc"] = pd.to_datetime(w.valid, utc=True)
    w["snow"] = w.wxcodes.fillna("").str.contains("SN").astype(int)
    w["rain"] = w.wxcodes.fillna("").str.contains("RA|DZ").astype(int)
    w = w.drop(columns=["valid", "station", "wxcodes"]).sort_values("t_utc").drop_duplicates("t_utc")
    w.to_parquet(OUT / "weather_mdw.parquet", index=False)
    print(f"weather: {len(w):,} observations, {w.t_utc.min():%Y-%m-%d} to {w.t_utc.max():%Y-%m-%d}; "
          f"snow reports {w.snow.sum()}, rain reports {w.rain.sum()}")


# ------------------------------------------------------------- step 4: cases

def expected_time_profile(h, sp):
    """Median cumulative minutes along each pattern, by hour and day type, from
    the train split only."""
    tr = h[split_of(h.arr_local) == "train"].sort_values(["trip", "stop_seq"]).copy()
    tr["seg_min"] = tr.groupby("trip").arr_utc.diff().dt.total_seconds() / 60
    tr = tr[tr.seg_min.between(0, 30)]
    tr["hour"] = tr.arr_local.dt.hour
    tr["daytype"] = np.select([tr.arr_local.dt.dayofweek == 6, tr.arr_local.dt.dayofweek == 5],
                              ["sun", "sat"], "wkd")
    med = tr.groupby(["pid", "stop_seq", "hour", "daytype"]).seg_min.median().rename("seg").reset_index()
    fb = tr.groupby(["pid", "stop_seq"]).seg_min.median().rename("seg_all").reset_index()
    # A complete stop x hour x daytype grid, falling back to the all-hours median.
    grid = sp[["pid", "stop_seq", "stop_pdist"]].merge(
        pd.MultiIndex.from_product([range(24), ["wkd", "sat", "sun"]], names=["hour", "daytype"])
        .to_frame(index=False), how="cross")
    grid = grid.merge(med, how="left", on=["pid", "stop_seq", "hour", "daytype"])
    grid = grid.merge(fb, how="left", on=["pid", "stop_seq"])
    grid["seg"] = grid.seg.fillna(grid.seg_all).fillna(0)
    grid = grid.sort_values(["pid", "hour", "daytype", "stop_seq"])
    grid["cum_min"] = grid.groupby(["pid", "hour", "daytype"]).seg.cumsum()
    return grid[["pid", "hour", "daytype", "stop_seq", "stop_pdist", "cum_min"]]


def cases():
    from collect import parse_arrivals as P
    pings = P.pings_archive(ROUTE)
    pings = pings[pings.t_utc < CUTOFF.tz_convert("UTC")]
    sp = pd.read_csv(OUT / f"stop_pdist_{ROUTE}.csv", dtype={"pid": str, "stpid": str})
    # Only the columns cases() uses (all 22 columns x 5.6 M rows ran out of memory).
    h = pd.read_parquet(OUT / f"headways_archive_{ROUTE}.parquet", columns=[
        "trip", "vid", "pid", "tatripid", "stpid", "stop_seq", "stop_pdist", "arr_utc", "arr_local",
        "bracket_s", "headway_min", "headway_valid", "bunched", "service_date"])
    direction = sp.drop_duplicates("pid").set_index("pid").direction
    pings = pings[pings.pid.isin(direction.index)].copy()
    pings["direction"] = pings.pid.map(direction)

    # Issue time: the end of the slot holding the ping. Keep each bus's last ping per slot.
    pings["issue_utc"] = pings.t_utc.dt.floor(SLOT) + pd.Timedelta(SLOT)
    pings = pings.sort_values("t_utc").drop_duplicates(["vid", "issue_utc"], keep="last")

    # Position along the corridor in feet. 79th runs east-west, so longitude gives
    # one scale across patterns, whose pdist origins differ.
    sign = np.where(pings.direction == "East", 1.0, -1.0)
    feet_per_deg = 364_000 * np.cos(np.radians(41.75))
    pings["pos_ft"] = sign * pings.lon * feet_per_deg
    pings = pings.sort_values(["issue_utc", "direction", "pos_ft"])
    g = pings.groupby(["issue_utc", "direction"], sort=False)
    pings["gap_ahead_ft"] = g.pos_ft.shift(-1) - pings.pos_ft
    pings["gap_behind_ft"] = pings.pos_ft - g.pos_ft.shift(1)
    pings["buses_in_direction"] = g.vid.transform("size")

    # The last headway known at issue time: conservative "bunched now" state.
    known = h[h.headway_valid].assign(
        known_utc=lambda d: d.arr_utc + pd.to_timedelta(d.bracket_s, unit="s"))
    known = known.sort_values("known_utc")[["vid", "known_utc", "headway_min", "stop_pdist"]]
    pings = pd.merge_asof(pings.sort_values("issue_utc"), known.rename(
        columns={"headway_min": "last_headway_min", "stop_pdist": "last_stop_pdist"}),
        left_on="issue_utc", right_on="known_utc", by="vid",
        tolerance=pd.Timedelta("30min"), allow_exact_matches=True)
    pings["last_headway_age_min"] = (pings.issue_utc - pings.known_utc).dt.total_seconds() / 60

    # Expected time from the bus's position to each target stop on its pattern.
    prof = expected_time_profile(h, sp)
    loc = pings.issue_utc.dt.tz_convert(TZ)
    pings["hour"] = loc.dt.hour
    pings["dow"] = loc.dt.dayofweek
    pings["daytype"] = np.select([pings.dow == 6, pings.dow == 5], ["sun", "sat"], "wkd")
    tgt = sp[sp.stpid.isin(TARGETS)][["pid", "stpid", "stop_pdist", "stop_name"]].rename(
        columns={"stop_pdist": "target_pdist"})
    outcome = h[["vid", "stpid", "pid", "tatripid", "arr_utc", "headway_min", "headway_valid",
                 "bunched", "bracket_s", "service_date"]].sort_values("arr_utc")
    del h
    pings = pings.drop(columns=["lat", "lon", "des", "origtatripno", "t_local", "source",
                                "known_utc"], errors="ignore")

    # One month at a time: the ping x target-stop expansion is several million
    # rows, too much to hold at once on a busy machine.
    kept, missing, n0 = [], [], 0
    for _, pm in pings.groupby(pings.issue_utc.dt.strftime("%Y-%m"), sort=True):
        c = pm.merge(tgt, on="pid")
        c = c[c.target_pdist > c.pdist]
        frames = []
        for (pid, hour, daytype), d in c.groupby(["pid", "hour", "daytype"], sort=False):
            pr = prof[(prof.pid == pid) & (prof.hour == hour) & (prof.daytype == daytype)]
            if pr.empty:
                continue
            x, y = pr.stop_pdist.to_numpy(), pr.cum_min.to_numpy()
            frames.append(d.assign(expected_min=np.interp(d.target_pdist, x, y) - np.interp(d.pdist, x, y)))
        if not frames:
            continue
        c = pd.concat(frames, ignore_index=True)
        # The position is from the ping, but the forecast is issued at the slot's
        # end: lead is measured from issue, so remove the time since the ping.
        c["ping_age_min"] = (c.issue_utc - c.t_utc).dt.total_seconds() / 60
        c["expected_min"] = c.expected_min - c.ping_age_min

        # Keep cases whose expected travel time falls in a lead bucket.
        c["lead"] = np.nan
        for lead, (lo, hi) in LEADS.items():
            c.loc[c.expected_min.between(lo, hi, inclusive="left"), "lead"] = lead
        c = c.dropna(subset=["lead"])
        c["lead"] = c.lead.astype(int)

        # Outcome: this trip's own later arrival at the target.
        n0 += len(c)
        c = pd.merge_asof(c.sort_values("issue_utc"), outcome, left_on="issue_utc", right_on="arr_utc",
                          by=["vid", "stpid", "pid", "tatripid"], direction="forward",
                          allow_exact_matches=False, tolerance=pd.Timedelta("120min"))
        c["no_outcome"] = c.arr_utc.isna() | ~c.headway_valid.fillna(False).astype(bool)
        missing.append(c[c.no_outcome][
            ["issue_utc", "lead", "vid", "pid", "tatripid", "stpid", "hour", "dow", "pdist",
             "target_pdist", "gap_ahead_ft", "last_headway_min", "expected_min", "arr_utc", "headway_min",
             "headway_valid"]])
        kept.append(c[~c.no_outcome].drop(columns="no_outcome"))
    m = pd.concat(missing, ignore_index=True)
    c = pd.concat(kept, ignore_index=True)
    print(f"{n0:,} candidate cases; no valid outcome: {len(m) / n0:.1%}")
    missing_by_lead = (m.groupby("lead").size() / (m.groupby("lead").size() + c.groupby("lead").size())).round(3).to_dict()
    m.assign(split=lambda d: split_of(d.issue_utc.dt.tz_convert(TZ))).astype({"tatripid": str}).to_parquet(
        OUT / f"cases_missing_{ROUTE}.parquet", index=False)
    c["realized_min"] = (c.arr_utc - c.issue_utc).dt.total_seconds() / 60

    # Inputs.
    c["service_date"] = c.service_date.astype(str)
    c["target_hour"] = (c.issue_utc + pd.to_timedelta(c.expected_min, unit="m")).dt.tz_convert(TZ).dt.hour
    sched = pd.read_parquet(OUT / f"schedule_{ROUTE}.parquet").rename(columns={"hour": "target_hour"})
    c = c.merge(sched[["stpid", "target_hour", "service_date", "sched_headway_min"]],
                how="left", on=["stpid", "target_hour", "service_date"])
    c["bunched_rel"] = c.headway_min < REL_FRACTION * c.sched_headway_min
    cal = pd.read_csv(DATA / "calendar/calendar.csv", dtype=str)[
        ["date", "cps_student_day", "cta_sunday_service", "dst_change"]]
    for col in ("cps_student_day", "cta_sunday_service", "dst_change"):
        cal[col] = cal[col].astype(int)
    c = c.merge(cal, how="left", left_on="service_date", right_on="date").drop(columns="date")
    w = pd.read_parquet(OUT / "weather_mdw.parquet").rename(columns={"t_utc": "wx_utc"})
    c = pd.merge_asof(c.sort_values("issue_utc"), w.sort_values("wx_utc"), left_on="issue_utc",
                      right_on="wx_utc", direction="backward", tolerance=pd.Timedelta("3h"))
    c["split"] = split_of(c.issue_utc.dt.tz_convert(TZ))
    # Geometry: buses leave a terminal evenly spaced and bunching builds with
    # distance (1-2% at the start of route 79, ~18% by mile 6). pdist is measured
    # from the pattern's own start, so short-turn trips count from where they began.
    c["miles_from_start"] = c.pdist / 5280
    c["target_miles_from_start"] = c.target_pdist / 5280

    keep = ["split", "service_date", "issue_utc", "lead", "expected_min", "ping_age_min", "vid", "pid", "tatripid",
            "direction", "stpid", "stop_name", "hour", "dow", "daytype", "pdist", "target_pdist",
            "miles_from_start", "target_miles_from_start", "gap_ahead_ft", "gap_behind_ft", "buses_in_direction", "last_headway_min",
            "last_headway_age_min", "sched_headway_min", "cps_student_day", "cta_sunday_service",
            "dst_change", "tmpf", "sknt", "vsby", "p01i", "snow", "rain",
            "arr_utc", "realized_min", "headway_min", "bunched", "bunched_rel", "bracket_s"]
    c = c[keep].astype({"tatripid": str})
    c.to_parquet(OUT / f"cases_{ROUTE}.parquet", index=False)
    report(c, missing_by_lead)


def report(c, missing_by_lead):
    print(f"\n{len(c):,} forecast cases over {c.service_date.nunique()} service days")
    print("no valid outcome by lead:", missing_by_lead)
    t = c.groupby(["split", "lead"]).agg(cases=("bunched", "size"), days=("service_date", "nunique"),
                                         bunched=("bunched", "mean"), bunched_rel=("bunched_rel", "mean"),
                                         expected=("expected_min", "median"), realized=("realized_min", "median"))
    print(t.round(3).to_string())
    print("\nmissing inputs:")
    print(c[["gap_ahead_ft", "gap_behind_ft", "last_headway_min", "sched_headway_min",
             "cps_student_day", "tmpf"]].isna().mean().round(3).to_string())
    # Leakage checks: these must all hold.
    assert (c.arr_utc > c.issue_utc).all()
    assert (c.issue_utc < CUTOFF.tz_convert("UTC")).all()
    assert (c.last_headway_age_min.dropna() >= 0).all()
    print("\nleakage checks passed: outcome after issue, nothing past the cutoff, "
          "state known at issue")


STEPS = dict(headways=lambda: (headways("archive"), headways("logger")),
             schedule=schedule, weather=weather, cases=cases)

if __name__ == "__main__":
    for name in sys.argv[1:] or ["all"]:
        for step in (STEPS if name == "all" else [name]):
            print(f"=== {step}", flush=True)
            STEPS[step]()
