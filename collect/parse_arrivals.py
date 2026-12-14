"""
Turn bus positions into stop arrival times.

    python parse_arrivals.py archive     # Mansueto 5-min archive (training)
    python parse_arrivals.py logger      # our 30-s logger (precise / live)
    python parse_arrivals.py both

Terms (CTA Bus Tracker field names)
  ping      one reported position of one bus at one moment
  vid       vehicle ID (the bus)
  pid       pattern ID: one exact path a route drives (a direction plus a variant
            such as a full run or a short turn); CTA issues new ones when it reroutes
  pdist     feet the bus has travelled along its pattern
  tmstmp    when CTA took the position, Chicago local time with no zone attached
  tatripid, origtatripno   CTA's trip identifiers; with vid and pid they separate trips
  stpid     stop ID
  arrival   the moment a bus reached a stop's position along its pattern
  headway   time between consecutive arrivals at one stop in one direction
            (built later, in analysis/build_dataset.py; under 2 min counts as bunched)

Method
  1. Pings: (vehicle, time, pattern pid, pdist = feet travelled along pattern).
     Archive timestamps are minute-resolution local Chicago time; logger
     timestamps are second-resolution. Both become UTC.
  2. Stop positions: each pattern's geometry is rebuilt from the pings
     themselves (median lat/lon per 100-ft pdist bin), then every GTFS stop on
     the route is projected onto it. A stop gets a pdist on that pattern if it
     lies within STOP_SNAP_M of the line and runs the same direction. This needs
     no API key and uses exactly the pdist scale the buses report.
  3. Trips: pings grouped by (vehicle, pid, tatripid, origtatripno), split on
     gaps > TRIP_GAP_MIN. pdist is made non-decreasing (GPS jitter).
  4. Arrivals: a stop at pdist s between consecutive pings (p1 < s <= p2) gets
     t = t1 + (s - p1) / (p2 - p1) * (t2 - t1). bracket_s = t2 - t1 records how
     much interpolation was involved, i.e. how trustworthy the time is.

Settings: [parser], [project] and [paths] in config.toml.
Output: data/derived/arrivals_<source>_<route>.parquet and stop_pdist_<route>.csv
"""

import glob
import gzip
import json
import sqlite3
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import CFG, path  # noqa: E402

DATA = path("data")
OUT = DATA / "derived"
ARCHIVE = path("archive")
LOGGER_DB = path("logger_db")
GTFS = path("gtfs_current")
ROUTE = CFG["project"]["route"]
TZ = CFG["project"]["timezone"]
DAY_START_H = CFG["project"]["service_day_start_hour"]

P = CFG["parser"]
BIN_FT = P["bin_ft"]                   # pattern-geometry resolution
STOP_SNAP_M = P["stop_snap_m"]         # max stop-to-pattern distance
TRIP_GAP_MIN = P["trip_gap_min"]       # longer silence starts a new trip
MAX_BRACKET_MIN = P["max_bracket_min"] # don't interpolate across longer ping gaps
BACKSLIDE_FT = P["backslide_ft"]       # pdist may jitter backwards this much without comment
MINUTE_OFFSET_S = P["archive_minute_offset_s"]


# ---------------------------------------------------------------- pings

def pings_archive(route):
    parts = []
    for f in sorted(glob.glob(str(ARCHIVE / "*.csv.gz"))):
        d = pd.read_csv(f, dtype=str, usecols=["vid", "tmstmp", "lat", "lon", "pid", "rt",
                                                "pdist", "tatripid", "origtatripno", "des"])
        parts.append(d[d.rt == route])
    a = pd.concat(parts, ignore_index=True)
    # Minute-resolution stamps are truncated (14:05 means 14:05:00-14:05:59).
    # Taking the minute's midpoint removes a -30 s bias measured against the
    # 30-s logger on overlapping buses (Oct 24, 2026: median -31 s before).
    a["t_local"] = pd.to_datetime(a.tmstmp, format="%Y%m%d %H:%M") + pd.Timedelta(seconds=MINUTE_OFFSET_S)
    return finish_pings(a, "archive")


def pings_logger(route, db=LOGGER_DB):
    rows = []
    con = sqlite3.connect(f"file:{Path(db).resolve().as_posix()}?mode=ro", uri=True)  # read-only
    for (blob,) in con.execute("SELECT body_gz FROM raw_poll WHERE endpoint='getvehicles' AND ok=1"):
        for v in json.loads(gzip.decompress(blob))["bustime-response"].get("vehicle", []):
            if v.get("rt") == route:
                rows.append(v)
    a = pd.DataFrame(rows).astype(str)
    a["t_local"] = pd.to_datetime(a.tmstmp, format="%Y%m%d %H:%M:%S")
    return finish_pings(a, "logger")


def finish_pings(a, source):
    a["pid"] = a.pid.str.replace(r"\.0$", "", regex=True)  # archive mixes 1612 / 1612.0
    for c in ("lat", "lon", "pdist"):
        a[c] = pd.to_numeric(a[c], errors="coerce")
    a = a.dropna(subset=["lat", "lon", "pdist", "t_local"])
    # Local -> UTC; everything downstream works in UTC. On the DST fall-back night
    # 01:00-02:00 happens twice; 'NaT' marks those ambiguous pings (about an hour of
    # data), which are then dropped. A spring-forward time that never existed is
    # moved to the first valid time.
    a["t_utc"] = (a.t_local.dt.tz_localize(TZ, ambiguous="NaT", nonexistent="shift_forward")
                  .dt.tz_convert("UTC"))
    n_amb = a.t_utc.isna().sum()
    a = a.dropna(subset=["t_utc"])
    a = a.drop_duplicates(["vid", "t_utc", "pdist"])
    print(f"[{source}] {len(a):,} pings, {a.pid.nunique()} patterns, "
          f"{n_amb} DST-ambiguous dropped", flush=True)
    a["source"] = source
    return a[["source", "vid", "t_local", "t_utc", "pid", "pdist", "lat", "lon",
              "tatripid", "origtatripno", "des"]]


# ---------------------------------------------------------------- stops

def route_stops(route):
    """GTFS stops served by the route, with GTFS direction (East/West...).
    Reads the timetable pinned in [paths] gtfs_current, so a new download changes nothing
    until you point the config at it."""
    z = zipfile.ZipFile(GTFS)
    trips = pd.read_csv(z.open("trips.txt"), dtype=str)
    trips = trips[trips.route_id == route][["trip_id", "direction"]]
    keep = set(trips.trip_id)
    st = pd.concat(c[c.trip_id.isin(keep)] for c in
                   pd.read_csv(z.open("stop_times.txt"), dtype=str,
                               usecols=["trip_id", "stop_id"], chunksize=500_000))
    sd = st.merge(trips, on="trip_id")[["stop_id", "direction"]].drop_duplicates()
    stops = pd.read_csv(z.open("stops.txt"), dtype=str)[["stop_id", "stop_name", "stop_lat", "stop_lon"]]
    out = sd.merge(stops, on="stop_id")
    out[["stop_lat", "stop_lon"]] = out[["stop_lat", "stop_lon"]].astype(float)
    return out


def local_xy(lat, lon, lat0):
    """Lat/lon (WGS84 degrees) -> flat x/y metres around latitude lat0 (equirectangular).
    Distortion is well under 1% over a ~15 km corridor. Returns (x from lon, y from lat)."""
    return (np.radians(lon) * 6_371_000 * np.cos(np.radians(lat0)),
            np.radians(lat) * 6_371_000)


def pattern_geometry(pings):
    g = pings.assign(b=(pings.pdist // BIN_FT) * BIN_FT)
    return {pid: d.groupby("b")[["lat", "lon"]].median().reset_index()
            for pid, d in g.groupby("pid") if d.b.nunique() >= 20}


def pattern_direction(geo):
    lon = geo.lon.to_numpy()
    lat = geo.lat.to_numpy()
    dx, dy = lon[-1] - lon[0], lat[-1] - lat[0]
    if abs(dx) >= abs(dy):
        return "East" if dx > 0 else "West"
    return "North" if dy > 0 else "South"


def stop_pdists(geos, stops):
    lat0 = stops.stop_lat.mean()
    rows = []
    for pid, geo in geos.items():
        direction = pattern_direction(geo)
        gx, gy = local_xy(geo.lat.to_numpy(), geo.lon.to_numpy(), lat0)
        p = geo.b.to_numpy() + BIN_FT / 2
        ax, ay, bx, by = gx[:-1], gy[:-1], gx[1:], gy[1:]
        seg = np.stack([bx - ax, by - ay], 1)
        seg_len2 = np.maximum((seg ** 2).sum(1), 1e-9)
        cand = stops[stops.direction == direction]
        sx, sy = local_xy(cand.stop_lat.to_numpy(), cand.stop_lon.to_numpy(), lat0)
        for (_, s), x, y in zip(cand.iterrows(), sx, sy):
            u = np.clip(((x - ax) * seg[:, 0] + (y - ay) * seg[:, 1]) / seg_len2, 0, 1)
            px, py = ax + u * seg[:, 0], ay + u * seg[:, 1]
            d = np.hypot(px - x, py - y)
            i = int(d.argmin())
            if d[i] <= STOP_SNAP_M:
                rows.append(dict(pid=pid, direction=direction, stpid=s.stop_id,
                                 stop_name=s.stop_name, snap_m=round(float(d[i]), 1),
                                 stop_pdist=float(p[i] + u[i] * (p[i + 1] - p[i]))))
    sp = pd.DataFrame(rows).sort_values(["pid", "stop_pdist"])
    sp["stop_seq"] = sp.groupby("pid").cumcount() + 1
    return sp


# ---------------------------------------------------------------- arrivals

def arrivals(pings, sp):
    p = pings.sort_values(["vid", "t_utc"]).copy()
    key = ["vid", "pid", "tatripid", "origtatripno"]
    new = (p[key].ne(p[key].shift()).any(axis=1)
           | (p.t_utc.diff() > pd.Timedelta(minutes=TRIP_GAP_MIN)))
    p["trip"] = new.cumsum()
    stops_by_pid = {k: g for k, g in sp.groupby("pid")}
    out = []
    for trip, d in p.groupby("trip", sort=False):
        s = stops_by_pid.get(d.pid.iat[0])
        if s is None or len(d) < 2:
            continue
        pd_ = d.pdist.to_numpy()
        # A large backslide is a re-start or bad assignment: keep the longer run.
        if (np.diff(pd_) < -BACKSLIDE_FT).any():
            continue
        pd_ = np.maximum.accumulate(pd_)
        t = d.t_utc.astype("int64").to_numpy() / 1e9
        sp_ = s.stop_pdist.to_numpy()
        idx = np.searchsorted(pd_, sp_, side="left")       # first ping with pdist >= stop
        ok = (idx > 0) & (idx < len(pd_))
        i2 = idx[ok]
        i1 = i2 - 1
        p1, p2, t1, t2 = pd_[i1], pd_[i2], t[i1], t[i2]
        frac = np.where(p2 > p1, (sp_[ok] - p1) / np.maximum(p2 - p1, 1e-9), 1.0)
        tt = t1 + frac * (t2 - t1)
        keep = (t2 - t1) <= MAX_BRACKET_MIN * 60
        ss = s[ok][keep]
        out.append(pd.DataFrame(dict(
            source=d.source.iat[0], trip=trip, vid=d.vid.iat[0], pid=d.pid.iat[0],
            tatripid=d.tatripid.iat[0], des=d.des.iat[0],
            direction=ss.direction.to_numpy(), stpid=ss.stpid.to_numpy(),
            stop_name=ss.stop_name.to_numpy(), stop_seq=ss.stop_seq.to_numpy(),
            stop_pdist=ss.stop_pdist.to_numpy(),
            arr_utc=pd.to_datetime(tt[keep], unit="s", utc=True),
            bracket_s=(t2 - t1)[keep])))
    a = pd.concat(out, ignore_index=True)
    a["arr_local"] = a.arr_utc.dt.tz_convert(TZ)
    # Service day: 3 am to 3 am local, so a 1 am trip belongs to the evening before.
    a["service_date"] = (a.arr_local - pd.Timedelta(hours=DAY_START_H)).dt.date
    return a


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "archive"
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {"archive": pings_archive, "logger": pings_logger}
    names = list(sources) if which == "both" else [which]
    pings = pd.concat([sources[n](ROUTE) for n in names], ignore_index=True)

    # Stop positions come from all available pings so rare patterns get geometry
    # too. A single-source run reuses the existing file, so a logger-only update
    # never replaces archive-built geometry with a thinner version.
    sp_file = OUT / f"stop_pdist_{ROUTE}.csv"
    if which == "both" or not sp_file.exists():
        sp = stop_pdists(pattern_geometry(pings), route_stops(ROUTE))
        sp.to_csv(sp_file, index=False)
    else:
        sp = pd.read_csv(sp_file, dtype={"pid": str, "stpid": str})
    print(f"stop positions: {len(sp)} (pattern, stop) pairs over {sp.pid.nunique()} patterns; "
          f"median snap {sp.snap_m.median():.1f} m", flush=True)

    for n in names:
        a = arrivals(pings[pings.source == n], sp)
        f = OUT / f"arrivals_{n}_{ROUTE}.parquet"
        a.to_parquet(f, index=False)
        print(f"[{n}] {len(a):,} arrivals from {a.trip.nunique():,} trips over "
              f"{a.service_date.nunique()} service days -> {f.name}")
        print(f"[{n}] interpolation bracket: median {a.bracket_s.median():.0f} s, "
              f"90th pct {a.bracket_s.quantile(.9):.0f} s", flush=True)


if __name__ == "__main__":
    main()
