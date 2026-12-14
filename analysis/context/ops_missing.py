"""
Do missing outcomes and the dwell ensemble's tail cases come from CTA operations
(short-turns, mid-route insertions, buses leaving service) or from tracking and parsing?

    python -m analysis.context.ops_missing [--cache DIR] [--out DIR]

A diagnostic for decision H1 and the dwell notes ("Spread and reliability"). Live period
only (Nov 3 - Dec 7, 2026), where the 30-s logger gives every bus's pattern, destination,
block (tablockid) and distance along the pattern.

Part 1, cases without an outcome. The live candidate cases are rebuilt exactly as
live_cases.py builds them (same inputs, same lead buckets, same outcome merge), and each
case without a 30-s outcome is followed forward from its issue time through the bus's own
30-s pings:

  served     the bus reached the target, so the outcome exists on the street and was lost
             in tracking or parsing: the parser dropped the whole trip for one backward
             jump of more than 300 ft; a ping gap or a trip split straddles the stop; the
             trip was relabelled (pattern or trip id) before the stop; the distance along
             the pattern froze while the bus moved; or the bus had passed the stop by the
             issue time
  terminal   the target is the last stop of the bus's pattern and the bus ended its trip
             there, but its last ping falls short of the stop's position
  short-turn the bus turned back (or switched to a shorter pattern) before the target
  left       the bus stopped serving route 79 before the target: reassigned to another
             route, taken out at the garage pull-in point (79th & Wentworth, where the
             garage trips start and end), or replaced on its block by another bus
  gap        the bus fell silent and reappeared where it must have passed the stop unseen:
             at the far terminal in time to have finished the trip, beyond the stop going
             the other way, or further along the same trip (a plain tracking gap)
  outage     the logger itself had no route-79 data at the time
  ambiguous  the bus vanished mid-route, or reappeared where it may or may not have
             passed the stop
  definitional  the bus arrived, but the headway was invalid (over 60 min, or across a
             logger outage)

Part 2, what dropped trips do to the outcomes that were kept. A trip the parser drops has
no arrivals at any stop, so the bus behind it is timed against the bus before it. The
dropped trips are re-interpolated (same rule, no drop) and the target-stop headways
recomputed; nothing frozen is touched.

Part 3, the dwell ensemble's tails (results/forecasts/dwell_forecasts_live.parquet; pit = share of
members below the realized headway). Low tail: pit < 0.1; high tail: pit >= 0.9. Every live
case is classified both ways, so each reason's tail rate can be set against the 10% a
calibrated ensemble would give.
  low side   where the realized leader at the target (the bus recorded just before) was at
             the issue time: in the simulator's state (dwell_states_live.pkl) ahead of the
             case bus, or behind it, or already past with its passage known; or not in the
             state, and then where its run in this direction began: round the route terminal,
             at a short pattern's end (scheduled turn-back), mid-pattern (short-turn), out of
             the garage at Wentworth or another mid-route pattern start, off another route,
             or nowhere (a tracking gap)
  high side  first, whether a bus between the case bus and its recorded leader lost its whole
             trip to the parser (part 2 puts it back); otherwise the nearest bus ahead in the
             simulator's state whose pattern reaches the target: did it reach the target
             first, did the case bus pass it, or what happened to it (followed as in part 1)

Reads collect/cta_raw.sqlite read-only (sqlite URI, mode=ro); calls no API.
Writes results/ops_missing_cases.parquet, results/ops_missing_summary.csv,
results/ops_missing_by_state.csv, results/ops_restored_outcomes.csv,
results/ops_dwell_tails.parquet, results/ops_dwell_tails_summary.csv,
results/ops_examples.txt, results/ops_schedule_check.csv
"""

import argparse
import gzip
import json
import os
import pickle
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401
FC = path("forecasts")  # results/forecasts: the published forecasts
FC.mkdir(parents=True, exist_ok=True)


sys.dont_write_bytecode = True   # leave no __pycache__ beside the frozen scripts
from analysis.data import build_dataset as BD  # noqa: E402

D, RES = path("data") / "derived", path("results")
DB = path("logger_db")
TZ = CFG["project"]["timezone"]
FT_PER_DEG = 364_000 * np.cos(np.radians(41.75))   # east-west feet per degree of longitude
GARAGE_LON = -87.6298        # 79th & Wentworth: the 77th Street garage's pull-in/out stop
GARAGE_FT = 1500
TURN_FT = 3000               # a turn-back starts within this distance of where the trip ended
TURN_MIN = 60
NEAR_END_FT = 1500           # "at the end of its pattern"
STILL_MIN = 15               # stationary this long before vanishing or turning
PASS_MARGIN_FT = 300         # longitude test: this far beyond the stop
WINDOW_EXTRA_MIN = 60        # follow the bus until expected arrival + this
LOOK_MIN = 360               # look for a reappearance this long after the bus vanished
LIVE = tuple(CFG["forecast"]["live"])
LOGGER_END_UTC = "2026-12-08T22:20"   # pings_logger30_79.parquet ends 2026-12-08 22:18 UTC
TARGET_LONLAT = {  # GTFS stops.txt (cta_gtfs_2026-10-26.zip)
    "2661": (-87.66324186, 41.75043279), "2670": (-87.68261775, 41.75020783),
    "2679": (-87.70224609, 41.74988627), "2689": (-87.72167307, 41.74962598),
    "2698": (-87.74101272, 41.74925242), "2762": (-87.64419361, 41.75058375),
    "17097": (-87.62494668, 41.75090636), "2785": (-87.60547211, 41.75122065),
    "2794": (-87.58620516, 41.7514379), "17697": (-87.57579027, 41.75154049)}
CROSS = [(-87.5449, "Lake Shore Dr"), (-87.5758, "Jeffery"), (-87.5862, "Stony Island"),
         (-87.6055, "Cottage Grove"), (-87.6155, "King Dr"), (-87.6249, "Red Line"),
         (-87.6298, "Wentworth (garage)"), (-87.6340, "Vincennes"), (-87.6442, "Halsted"),
         (-87.6545, "Racine"), (-87.6632, "Ashland"), (-87.6728, "Damen"),
         (-87.6826, "Western"), (-87.6925, "California"), (-87.7022, "Kedzie"),
         (-87.7217, "Pulaski"), (-87.7410, "Cicero"), (-87.7332, "Ford City")]


def cross_street(lon):
    if not np.isfinite(lon):
        return "?"
    i = int(np.argmin([abs(lon - x) for x, _ in CROSS]))
    return CROSS[i][1]


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:5.0f}s] {msg}", flush=True)


# ------------------------------------------------------------------ inputs

def read_logger(cache=None):
    """Every getvehicles poll, read-only: route-79 rows with block and schedule fields,
    other-route rows for buses that ever ran on 79, and per-poll counts."""
    if cache and (Path(cache) / "ops_db79.parquet").exists():
        c = Path(cache)
        return (pd.read_parquet(c / "ops_db79.parquet"), pd.read_parquet(c / "ops_dbother.parquet"),
                pd.read_parquet(c / "ops_polls.parquet"))
    vids79 = set(pd.read_parquet(D / "pings_logger30_79.parquet", columns=["vid"]).vid.astype(str).unique())
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    f79 = ["vid", "tmstmp", "pid", "pdist", "des", "tatripid", "origtatripno", "tablockid", "stst", "lat", "lon"]
    r79, rot, polls = [], [], []
    for req, blob in con.execute("SELECT requested_at, body_gz FROM raw_poll WHERE endpoint='getvehicles' "
                                 "AND ok=1 AND requested_at < ? ORDER BY id", (LOGGER_END_UTC,)):
        try:
            vs = json.loads(gzip.decompress(blob))["bustime-response"].get("vehicle", [])
        except (ValueError, KeyError, TypeError, OSError):
            polls.append((req, -1, 0))
            continue
        n79 = 0
        for v in vs:
            rt = v.get("rt")
            if rt == "79":
                n79 += 1
                r79.append(tuple(str(v.get(k, "")) for k in f79))
            elif str(v.get("vid")) in vids79:
                rot.append((str(v.get("vid")), rt, str(v.get("tmstmp")), str(v.get("pid")),
                            str(v.get("tablockid"))))
        polls.append((req, len(vs), n79))
    con.close()
    a = pd.DataFrame(r79, columns=f79)
    o = pd.DataFrame(rot, columns=["vid", "rt", "tmstmp", "pid", "tablockid"])
    q = pd.DataFrame(polls, columns=["req", "n_veh", "n79"])
    for d in (a, o):
        d["t_utc"] = (pd.to_datetime(d.tmstmp, format="%Y%m%d %H:%M:%S")
                      .dt.tz_localize(TZ, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC"))
    q["req"] = pd.to_datetime(q.req, utc=True)
    a = a.dropna(subset=["t_utc"])
    o = o.dropna(subset=["t_utc"]).drop_duplicates(["vid", "t_utc", "rt"])
    if cache:
        Path(cache).mkdir(parents=True, exist_ok=True)
        a.to_parquet(Path(cache) / "ops_db79.parquet", index=False)
        o.to_parquet(Path(cache) / "ops_dbother.parquet", index=False)
        q.to_parquet(Path(cache) / "ops_polls.parquet", index=False)
    return a, o, q


def parser_trips(sp):
    """The 30-s pings exactly as parse_arrivals.arrivals() cut them into trips."""
    p = pd.read_parquet(D / "pings_logger30_79.parquet",
                        columns=["vid", "t_local", "t_utc", "pid", "pdist", "lat", "lon", "tatripid", "origtatripno"])
    p = p.sort_values(["vid", "t_utc"]).reset_index(drop=True)   # the parser's order
    key = ["vid", "pid", "tatripid", "origtatripno"]
    new = p[key].ne(p[key].shift()).any(axis=1) | (p.t_utc.diff() > pd.Timedelta(minutes=20))
    p["trip"] = new.cumsum()
    dp = p.groupby("trip").pdist.diff()
    p["backjump"] = dp < -300
    tr = p.groupby("trip").agg(vid=("vid", "first"), pid=("pid", "first"), tat=("tatripid", "first"),
                               n=("pdist", "size"), t0=("t_utc", "first"), t1=("t_utc", "last"),
                               p0=("pdist", "first"), pmax=("pdist", "max"))
    tr["dropped"] = tr.index.isin(p.trip[p.backjump].unique()) & tr.pid.isin(sp.pid.unique()) & (tr.n >= 2)
    tr["end_ft"] = tr.pid.map(tr.groupby("pid").pmax.quantile(.95))
    return p, tr


def live_candidates(sp):
    """live_cases.py up to the outcome merge, keeping the cases it drops."""
    ha = pd.read_parquet(D / "headways_archive_79.parquet", columns=["trip", "pid", "stop_seq", "arr_utc", "arr_local"])
    prof = BD.expected_time_profile(ha, sp)
    del ha
    pings = pd.read_parquet(D / "pings_thinned_79.parquet")
    hcols = ["trip", "vid", "pid", "tatripid", "stpid", "arr_utc", "bracket_s", "headway_min",
             "headway_valid", "bunched", "service_date"]
    h_in = pd.read_parquet(D / "headways_thinned_79.parquet", columns=hcols)
    h_true = pd.read_parquet(D / "headways_logger30_79.parquet", columns=hcols[1:])
    direction = sp.drop_duplicates("pid").set_index("pid").direction
    pings = pings[pings.pid.isin(direction.index)].copy()
    pings["direction"] = pings.pid.map(direction)
    pings["issue_utc"] = pings.t_utc.dt.floor(BD.SLOT) + pd.Timedelta(BD.SLOT)
    pings = pings.sort_values("t_utc").drop_duplicates(["vid", "issue_utc"], keep="last")
    sign = np.where(pings.direction == "East", 1.0, -1.0)
    pings["pos_ft"] = sign * pings.lon * FT_PER_DEG
    pings = pings.sort_values(["issue_utc", "direction", "pos_ft"])
    g = pings.groupby(["issue_utc", "direction"], sort=False)
    pings["gap_ahead_ft"] = g.pos_ft.shift(-1) - pings.pos_ft
    known = h_in[h_in.headway_valid].assign(known_utc=lambda d: d.arr_utc + pd.to_timedelta(d.bracket_s, unit="s"))
    known = known.sort_values("known_utc")[["vid", "known_utc", "headway_min"]]
    pings = pd.merge_asof(pings.sort_values("issue_utc"), known.rename(columns={"headway_min": "last_headway_min"}),
                          left_on="issue_utc", right_on="known_utc", by="vid", tolerance=pd.Timedelta("30min"),
                          allow_exact_matches=True)
    loc = pings.issue_utc.dt.tz_convert(TZ)
    pings["hour"] = loc.dt.hour
    pings["daytype"] = np.select([loc.dt.dayofweek == 6, loc.dt.dayofweek == 5], ["sun", "sat"], "wkd")
    day = loc.dt.strftime("%Y-%m-%d")
    pings = pings[(day >= LIVE[0]) & (day <= LIVE[1])]
    tgt = sp[sp.stpid.isin(BD.TARGETS)][["pid", "stpid", "stop_pdist", "stop_name"]].rename(
        columns={"stop_pdist": "target_pdist"})
    c = pings.merge(tgt, on="pid")
    c = c[c.target_pdist > c.pdist]
    frames = []
    for (pid, hour, daytype), d in c.groupby(["pid", "hour", "daytype"], sort=False):
        pr = prof[(prof.pid == pid) & (prof.hour == hour) & (prof.daytype == daytype)]
        if pr.empty:
            continue
        x, y = pr.stop_pdist.to_numpy(), pr.cum_min.to_numpy()
        frames.append(d.assign(expected_min=np.interp(d.target_pdist, x, y) - np.interp(d.pdist, x, y)))
    c = pd.concat(frames, ignore_index=True)
    c["expected_min"] = c.expected_min - (c.issue_utc - c.t_utc).dt.total_seconds() / 60
    c["lead"] = np.nan
    for lead, (lo, hi) in BD.LEADS.items():
        c.loc[c.expected_min.between(lo, hi, inclusive="left"), "lead"] = lead
    c = c.dropna(subset=["lead"])
    c["lead"] = c.lead.astype(int)
    c["tatripid"] = c.tatripid.astype(str)
    h = h_true.assign(tatripid=h_true.tatripid.astype(str)).sort_values("arr_utc")
    c = pd.merge_asof(c.sort_values("issue_utc"), h[["vid", "stpid", "pid", "tatripid", "arr_utc", "headway_min",
                                                      "headway_valid"]],
                      left_on="issue_utc", right_on="arr_utc", by=["vid", "stpid", "pid", "tatripid"],
                      direction="forward", allow_exact_matches=False, tolerance=pd.Timedelta("120min"))
    c["has_truth"] = c.arr_utc.notna() & c.headway_valid.astype("boolean").fillna(False).astype(bool)
    c["direction"] = c.direction.astype(str)
    keep = ["issue_utc", "lead", "expected_min", "vid", "pid", "tatripid", "direction", "stpid", "stop_name",
            "hour", "daytype", "t_utc", "pdist", "target_pdist", "gap_ahead_ft", "last_headway_min", "has_truth",
            "arr_utc", "headway_min", "headway_valid"]
    return c[keep].reset_index(drop=True)


# ------------------------------------------------------------------ part 1: follow each bus

CLASS = {  # sub-reason prefix -> class
    "served": "tracking: bus served the stop, outcome lost",
    "terminal": "tracking: last stop of the pattern not reached by a ping",
    "gap": "tracking: silent, reappeared past the stop",
    "outage": "tracking: logger outage",
    "short-turn": "operations: short-turn",
    "left": "operations: left service",
    "ambiguous": "ambiguous: vanished, or can't tell whether it passed",
    "invalid": "definitional: arrived, headway invalid",
    "late": "late: still short of the stop",
}


def ping_tables(p, a79, sp):
    """Per-vehicle arrays of route-79 pings with direction and block."""
    dirn = sp.drop_duplicates("pid").set_index("pid").direction.to_dict()
    b = a79[["vid", "t_utc", "pid", "pdist", "tablockid"]].copy()
    b["pdist"] = pd.to_numeric(b.pdist, errors="coerce")
    b = b.dropna(subset=["pdist"]).astype({"pdist": "int64"}).drop_duplicates(["vid", "t_utc", "pid", "pdist"])
    q = p.merge(b, on=["vid", "t_utc", "pid", "pdist"], how="left", validate="many_to_one")
    assert len(q) == len(p)
    q["dir"] = q.pid.map(dirn).fillna("?")
    out = {}
    for vid, g in q.groupby("vid", sort=False):
        out[vid] = dict(t=g.t_utc.to_numpy(dtype="datetime64[ns]").astype("int64") / 1e9,
                        pid=g.pid.to_numpy(), tat=g.tatripid.to_numpy(), dir=g.dir.to_numpy(),
                        pdist=g.pdist.to_numpy().astype(float), lon=g.lon.to_numpy(), lat=g.lat.to_numpy(),
                        trip=g.trip.to_numpy(), block=g.tablockid.fillna("").to_numpy())
    return out


def pattern_end_lon(p, tr):
    """Longitude of each pattern's end (median of pings within 300 ft of its end)."""
    q = p.join(tr.end_ft, on="trip")
    q = q[q.pdist >= q.end_ft - 300]
    return q.groupby("pid").lon.median().to_dict()


# Westbound stop positions that the frozen stop file puts more than 250 ft past the real stop
# on the 2026 route shape (decision H12; results/stop_pdist_check.md, corrected 2026 table).
REAL_2026 = {("1599", "2670"): 38145, ("1599", "2679"): 43471, ("3498", "2670"): 38145,
             ("3498", "2679"): 43472, ("3498", "2689"): 48748, ("1609", "2670"): 14345,
             ("1609", "2689"): 24951, ("28322", "2670"): 14343, ("28322", "2679"): 19674,
             ("28322", "2698"): 30236}
FAST_FT_PER_MIN = 1500       # faster than any in-service bus on 79th (17 mph with stops)


def follow(m, P, tr, sp, other, polls, end_lon):
    spd = sp[sp.stpid.isin(BD.TARGETS)].set_index(["pid", "stpid"]).stop_pdist.to_dict()
    end_ft = tr.groupby("pid").end_ft.first().to_dict()
    dropped = tr.dropped.to_dict()
    oth = {v: (g.t_utc.to_numpy(dtype="datetime64[ns]").astype("int64") / 1e9, g.rt.to_numpy())
           for v, g in other.sort_values("t_utc").groupby("vid")}
    live_polls = np.sort(polls.loc[polls.n79 > 0, "req"].to_numpy(dtype="datetime64[ns]").astype("int64") / 1e9)
    blk = {}   # block -> [(ping times, vid)], to see whether another bus took a block over
    for vid, g in P.items():
        for bl in np.unique(g["block"]):
            if bl:
                blk.setdefault(bl, []).append((g["t"][g["block"] == bl], vid))
    margin = PASS_MARGIN_FT / FT_PER_DEG
    rows = []
    for r in m.itertuples(index=False):
        g = P[r.vid]
        t, pid, dr, pdist, lon, lat = g["t"], g["pid"], g["dir"], g["pdist"], g["lon"], g["lat"]
        n = len(t)
        ti = r.issue_utc.value / 1e9
        w_end = ti + (r.expected_min + WINDOW_EXTRA_MIN) * 60
        i0 = np.where((t <= ti) & (pid == r.pid) & (g["tat"] == r.tatripid))[0][-1]
        east = r.direction == "East"
        sgn = 1.0 if east else -1.0
        lon_t, lat_t = TARGET_LONLAT[r.stpid]

        def ahead_ft(x):   # how far past the stop a longitude is, in the direction of travel
            return sgn * (x - lon_t) * FT_PER_DEG

        # the journey: same direction (one-ping blips allowed), no silence over an hour
        j = i0
        while j + 1 < n:
            k = j + 1
            if t[k] - t[j] > 3600 or (dr[k] != r.direction and (k + 1 >= n or dr[k + 1] != r.direction)):
                break
            j = k
        jl_all = j
        J = np.arange(i0, jl_all + 1)
        Jw = J[t[J] <= w_end]
        sub, ev = None, {}
        if pd.notna(r.arr_utc):   # 0. it arrived (same key), the headway was invalid
            sub = "invalid: headway over 60 min" if r.headway_min > 60 else "invalid: across a logger outage or same bus"
        if sub is None:           # 1. did the bus pass the stop?
            same = pid[Jw] == r.pid
            pa = same & (pdist[Jw] >= r.target_pdist)
            other_s = np.array([spd.get((pp, r.stpid), np.nan) for pp in pid[Jw]])
            pb = ~same & (pdist[Jw] >= np.nan_to_num(other_s, nan=1e12))
            real = REAL_2026.get((r.pid, r.stpid), np.inf)
            pa2 = same & (pdist[Jw] >= real)
            pc = (np.abs(lat[Jw] - lat_t) < 0.0015) & (ahead_ft(lon[Jw]) >= PASS_MARGIN_FT)
            if r.stpid == "2698":   # Cicero: the route turns there, so longitude cannot tell
                pc[:] = False
            if (pa | pb).any():
                hit, how = np.where(pa | pb)[0][0], "pdist"
            elif pa2.any():
                hit, how = np.where(pa2)[0][0], "h12"
            elif pc.any():
                hit, how = np.where(pc)[0][0], "lon"
            else:
                hit = None
            if hit is not None:
                jp = Jw[hit]
                ev.update(t_pass=t[jp], pass_pid=pid[jp])
                if jp == i0:
                    sub = "served: had passed the stop by the issue time"
                elif how == "h12":
                    sub = "served: passed the real stop; the frozen stop position (H12) lies past where it was tracked"
                elif how == "lon":
                    sub = "served: moved past the stop while its distance along the pattern froze"
                elif pid[jp] != r.pid or g["tat"][jp] != r.tatripid:
                    sub = "served: relabelled (pattern or trip id) before the stop"
                elif dropped.get(g["trip"][jp], False):
                    sub = "served: whole trip dropped by the parser (one backward jump > 300 ft)"
                elif g["trip"][jp - 1] != g["trip"][jp]:
                    sub = "served: ping gap over 20 min split the trip at the stop"
                elif t[jp] - t[jp - 1] > 12 * 60:
                    sub = "served: ping gap over 12 min across the stop"
                else:
                    sub = "served: unexplained"
        if sub is None:           # 2. it did not pass: what came next?
            jl = Jw[-1]
            short_ft = -ahead_ft(lon[jl])
            away = np.abs(lon[Jw] - lon[jl]) * FT_PER_DEG > 200
            ev.update(t_last=t[jl], where=cross_street(lon[jl]), pid_last=pid[jl], short_of_stop_ft=short_ft,
                      still_min=(t[jl] - t[Jw][away].max()) / 60 if away.any() else (t[jl] - t[i0]) / 60)
            jn = jl_all + 1 if jl_all + 1 < n else None
            gap_n = (t[jn] - t[jl]) / 60 if jn is not None else np.inf
            ev["gap_next_min"] = gap_n
            at_end = pdist[jl] >= end_ft.get(pid[jl], np.inf) - NEAR_END_FT
            k = np.searchsorted(live_polls, t[jl] + 60)
            nxt_poll = live_polls[k] if k < len(live_polls) else np.inf
            ot, ort = oth.get(r.vid, (np.array([]), np.array([])))
            ko = np.searchsorted(ot, t[jl])
            t_oth = ot[ko] if ko < len(ot) else np.inf
            t_79 = t[jn] if jn is not None else np.inf
            at_garage = abs(lon[jl] - GARAGE_LON) * FT_PER_DEG <= GARAGE_FT
            far_term = (jn is not None and t_79 - t[jl] <= LOOK_MIN * 60
                        and abs(lon[jn] - end_lon.get(r.pid, np.nan)) * FT_PER_DEG <= TURN_FT
                        and (dr[jn] != r.direction or pdist[jn] < NEAR_END_FT))
            if jl < jl_all:
                sub = "late: still short of the stop at the expected time + 60 min"
            elif (r.target_pdist >= end_ft.get(r.pid, np.inf) - NEAR_END_FT
                  and pid[jl] == r.pid and pdist[jl] >= r.target_pdist - NEAR_END_FT):
                sub = "terminal: ended its trip at the stop (its pattern's last), short of the stop's position"
            elif pid[jl] != r.pid and at_end:
                sub = "short-turn: switched to a shorter pattern and ended it before the stop"
            elif jn is not None and gap_n <= TURN_MIN and dr[jn] != r.direction \
                    and abs(lon[jn] - lon[jl]) * FT_PER_DEG <= TURN_FT:
                sub = "short-turn: turned back before the stop"
            elif nxt_poll - t[jl] > 6 * 60:
                sub = "outage: the logger had no route-79 data right after the last ping"
            elif t_oth < t_79 and t_oth - t[jl] <= LOOK_MIN * 60:
                sub = f"left: reassigned to route {ort[ko]}"
            elif far_term:
                ev["reappear_at"] = cross_street(lon[jn])
                need = max(short_ft, 0) / FAST_FT_PER_MIN
                sub = ("gap: reappeared at the far terminal, in time to have served the stop" if gap_n >= need
                       else "ambiguous: reappeared at the far terminal too soon to have served the stop")
            elif at_garage and gap_n >= 20:
                sub = "left: pulled in at the garage (79th & Wentworth)"
            elif t_79 - t[jl] <= LOOK_MIN * 60:
                ev["reappear_at"] = cross_street(lon[jn])
                if dr[jn] != r.direction and gap_n <= 120:
                    if ahead_ft(lon[jn]) >= PASS_MARGIN_FT:
                        sub = "gap: passed the stop unseen, reappeared beyond it going the other way"
                    elif gap_n < (max(short_ft, 0) + max(-ahead_ft(lon[jn]), 0)) / FAST_FT_PER_MIN:
                        sub = "short-turn: turned back unseen before the stop"
                    else:
                        sub = "ambiguous: reappeared going the other way, may have passed the stop first"
                elif dr[jn] == r.direction and pid[jn] == r.pid and g["tat"][jn] == r.tatripid:
                    sub = ("gap: same trip resumed past the stop after an hour's silence"
                           if ahead_ft(lon[jn]) >= PASS_MARGIN_FT else
                           "late: same trip resumed short of the stop after an hour's silence")
                elif gap_n >= 90:
                    sub = "left: out of service, back on route 79 later"
                else:
                    sub = "ambiguous: reappeared elsewhere on route 79"
            else:
                bl = g["block"][jl]
                swap = None
                for tb, v in blk.get(bl, []):
                    if v != r.vid and ((tb > t[jl]) & (tb <= t[jl] + 7200)).any() \
                            and not ((tb >= t[jl] - 3 * 3600) & (tb < t[jl] - 300)).any():
                        swap = v
                        break
                if swap is not None:
                    sub = "left: replaced on its block by another bus"
                    ev["swap_vid"] = swap
                elif at_garage:
                    sub = "left: pulled in at the garage (79th & Wentworth)"
                else:
                    sub = "ambiguous: vanished mid-route, not seen again within 6 h"
        rows.append(dict(sub=sub, **ev))
    out = pd.DataFrame(rows, index=m.index)
    out["cls"] = out["sub"].str.split(":").str[0].map(CLASS)
    return out


# ------------------------------------------------------------------ part 2: dropped trips put back

def restored_arrivals(p, tr, sp, stops):
    """Arrivals of the trips the parser dropped, with its own rule minus the drop
    (pdist made non-decreasing, interpolation brackets up to 12 min), at the given stops."""
    s_by = {k: g.sort_values("stop_pdist") for k, g in sp[sp.stpid.isin(stops)].groupby("pid")}
    keep = set(tr.index[tr.dropped])
    rows = []
    for trip, d in p[p.trip.isin(keep)].groupby("trip", sort=False):
        s = s_by.get(d.pid.iat[0])
        if s is None:
            continue
        pdv = np.maximum.accumulate(d.pdist.to_numpy())
        tt = d.t_utc.astype("int64").to_numpy() / 1e9
        sv = s.stop_pdist.to_numpy()
        idx = np.searchsorted(pdv, sv, side="left")
        ok = (idx > 0) & (idx < len(pdv))
        i2 = idx[ok]
        i1 = i2 - 1
        p1, p2, t1, t2 = pdv[i1], pdv[i2], tt[i1], tt[i2]
        frac = np.where(p2 > p1, (sv[ok] - p1) / np.maximum(p2 - p1, 1e-9), 1.0)
        ta = t1 + frac * (t2 - t1)
        k = (t2 - t1) <= 12 * 60
        ss = s[ok][k]
        rows.append(pd.DataFrame(dict(trip=trip, vid=d.vid.iat[0], pid=d.pid.iat[0], tatripid=d.tatripid.iat[0],
                                      direction=ss.direction.to_numpy(), stpid=ss.stpid.to_numpy(),
                                      arr_utc=pd.to_datetime(ta[k], unit="s", utc=True), restored=True)))
    return pd.concat(rows, ignore_index=True)


def target_headways(arr_all_times, arr):
    """Headways at the target stops with build_dataset.headways()'s validity rules."""
    a = arr.sort_values(["stpid", "direction", "arr_utc"]).reset_index(drop=True)
    g = a.groupby(["stpid", "direction"], sort=False)
    a["prev_vid"] = g.vid.shift()
    a["prev_arr_utc"] = g.arr_utc.shift()
    a["prev_restored"] = g.restored.shift().astype("boolean").fillna(False).astype(bool)
    a["headway_min"] = (a.arr_utc - a.prev_arr_utc).dt.total_seconds() / 60
    t = np.sort(arr_all_times)
    big = np.diff(t) > BD.OUTAGE_MIN * 60
    out_start = t[:-1][big]
    prev = a.prev_arr_utc.astype("int64").to_numpy() / 1e9
    cur = a.arr_utc.astype("int64").to_numpy() / 1e9
    crosses = np.searchsorted(out_start, cur) > np.searchsorted(out_start, prev)
    a["headway_valid"] = (a.headway_min > 0) & (a.headway_min <= BD.MAX_HEADWAY_MIN) & a.prev_vid.notna() \
        & (a.prev_vid != a.vid) & ~crosses
    return a


def restore(c, m, p, tr, sp):
    """Outcomes with the dropped trips put back: the dropped buses' own cases, and the
    kept cases whose recorded leader skipped a dropped bus."""
    h = pd.read_parquet(D / "headways_logger30_79.parquet",
                        columns=["vid", "pid", "tatripid", "direction", "stpid", "arr_utc", "headway_min",
                                 "headway_valid"])
    all_t = h.arr_utc.astype("int64").to_numpy() / 1e9
    orig = h[h.stpid.isin(BD.TARGETS)].assign(restored=False)
    ra = restored_arrivals(p, tr, sp, BD.TARGETS)
    comb = target_headways(np.concatenate([all_t, ra.arr_utc.astype("int64").to_numpy() / 1e9]),
                           pd.concat([orig[["vid", "pid", "tatripid", "direction", "stpid", "arr_utc", "restored"]],
                                      ra[["vid", "pid", "tatripid", "direction", "stpid", "arr_utc", "restored"]]],
                                     ignore_index=True))
    comb["tatripid"] = comb.tatripid.astype(str)
    # every live case, outcome taken from the combined arrivals by the same merge as live_cases.py
    k = comb.rename(columns={"arr_utc": "arr2", "headway_min": "hw2", "headway_valid": "hv2"}).sort_values("arr2")
    cc = pd.merge_asof(c.drop(columns=["arr_utc", "headway_min", "headway_valid"]).sort_values("issue_utc"),
                       k[["vid", "stpid", "pid", "tatripid", "arr2", "hw2", "hv2", "restored", "prev_restored"]],
                       left_on="issue_utc", right_on="arr2", by=["vid", "stpid", "pid", "tatripid"],
                       direction="forward", allow_exact_matches=False, tolerance=pd.Timedelta("120min"))
    cc = cc.merge(c[["issue_utc", "vid", "stpid", "lead", "arr_utc", "headway_min"]],
                  on=["issue_utc", "vid", "stpid", "lead"], how="left", validate="one_to_one")
    cc["has2"] = cc.arr2.notna() & cc.hv2.astype("boolean").fillna(False).astype(bool)
    sub = m.set_index(["issue_utc", "vid", "stpid", "lead"])["sub"]
    cc["sub"] = sub.reindex(pd.MultiIndex.from_frame(cc[["issue_utc", "vid", "stpid", "lead"]])).to_numpy()
    return cc, ra, comb


# ------------------------------------------------------------------ part 3: the dwell ensemble's tails

KEY = ["issue_utc", "vid", "stpid", "lead"]
TOL_MIN = 1.0                # passage times this close count as the same passage

GROUP = {  # reason prefix -> group, for both tails
    "sim": "simulator: the buses it tracked moved differently than simulated",
    "leapfrog": "simulator: buses overtook each other",
    "turnaround": "normal service: turned at a route terminal",
    "scheduled": "operations (scheduled): turned at a short pattern's end",
    "short-turn": "operations: short-turn",
    "insertion": "operations: inserted mid-route",
    "pull-out": "normal service: pulled out at a route terminal",
    "left": "operations: left service",
    "tracking": "tracking",
    "truth": "tracking: the leader's passage lost from the outcome",
    "ambiguous": "ambiguous",
}


def leader_origin(L, d, ti, t_arr, P, oth, end_ft, route_ends, blk_first):
    """Where a bus that reached the stop just before the case bus came from, when the
    simulator's issue-time state did not have it."""
    g = P.get(L)
    if g is None:
        return "tracking: leader has no 30-s pings on route 79"
    t, dr = g["t"], g["dir"]
    w = np.where((t <= t_arr + 60) & (dr == d))[0]
    if not len(w):
        return "tracking: no 30-s ping on the leader's trip to the stop"
    j = w[-1]                     # back to the start of its run in this direction
    while j > 0 and dr[j - 1] == d and t[j] - t[j - 1] <= 20 * 60:
        j -= 1
    if t[j] <= ti - 600:          # already in this direction 10+ min before the issue time
        last = w[t[w] <= ti]
        if len(last) and t[last[-1]] > ti - 600:
            return "tracking: leader in this direction for 10+ min and pinging, missing from the 5-min state"
        return "tracking: leader silent for 10+ min before the issue time"
    where = cross_street(g["lon"][j])
    at_start = g["pdist"][j] < NEAR_END_FT
    route_term = at_start and min(abs(g["lon"][j] - x) for x in route_ends[d]) * FT_PER_DEG <= TURN_FT
    took = " (took over a block another bus had run that day)" if blk_first.get((g["block"][j], L), False) else ""
    prev = np.where((t < t[j]) & (t > t[j] - 3600) & (g["dir"] != d) & (g["dir"] != "?"))[0]
    if len(prev):                                   # it came from the other direction
        k = prev[-1]
        ended = g["pdist"][k] >= end_ft.get(g["pid"][k], np.inf) - NEAR_END_FT
        if route_term:
            return "turnaround: came round the route terminal from the other direction"
        if at_start and ended:
            return f"scheduled turn-back: ended a short pattern and started back at {where}"
        return f"short-turn: turned back before its terminal, rejoined at {where}"
    ot, ort = oth.get(L, (np.array([]), np.array([])))
    io = np.where((ot > t[j] - 3600) & (ot < t[j]))[0]
    if len(io):
        return f"insertion: came off route {ort[io[-1]]}, joined at {where}{took}"
    if route_term:
        return f"pull-out: started at the route terminal{took}"
    if at_start and abs(g["lon"][j] - GARAGE_LON) * FT_PER_DEG <= GARAGE_FT:
        return f"insertion: pulled out of the garage at Wentworth{took}"
    if at_start:
        return f"insertion: started a pattern mid-route at {where}{took}"
    before = np.where(t < t[j])[0]
    if len(before) and t[j] - t[before[-1]] < 3 * 3600:
        return f"tracking: reappeared partway along its trip after {int((t[j] - t[before[-1]]) / 60)} min silent"
    return f"ambiguous: first seen partway along its pattern at {where}{took}"


def tail_cases():
    """Live dwell forecasts with their realized and simulated leaders."""
    sys.dont_write_bytecode = True
    from analysis.models.simulator import dwell_sim as DS
    f = pd.read_parquet(FC / "dwell_forecasts_live.parquet", columns=KEY + ["pit", "h_sim_median"])
    cl = pd.read_parquet(D / "cases_live_79.parquet")
    cl = cl[(cl.split == "live") & cl.has_truth]
    f = f.merge(cl[KEY + ["pid", "tatripid", "direction", "pdist", "target_pdist", "expected_min", "arr_utc",
                          "headway_min", "last_headway_min"]], on=KEY, how="left", validate="one_to_one")
    f = f[f.pit.notna()].reset_index(drop=True)
    f["pit_tail"] = np.select([f.pit < 0.1, f.pit >= 0.9], ["low", "high"], "middle")
    h = pd.read_parquet(D / "headways_logger30_79.parquet", columns=["vid", "stpid", "arr_utc", "prev_vid",
                                                                    "prev_arr_utc"])
    f = f.merge(h.drop_duplicates(["vid", "stpid", "arr_utc"]), on=["vid", "stpid", "arr_utc"], how="left")
    with open(RES / "dwell_states_live.pkl", "rb") as fh:
        st = pickle.load(fh)
    snap, hist = st["snap"], st["hist"]
    snap["progress"] = np.where(snap.pre, snap.k_first - 1 + 0.5 * (~snap.terminal), snap.k_cur + snap.frac)
    f["kS"] = f.stpid.map({s: v[1] for s, v in DS.TARGET_K.items()}).astype(int)
    # the last passage at the stop that the simulator knew of at the issue time
    hk = np.full(len(f), np.datetime64("NaT"), dtype="datetime64[ns]")
    for d in ("West", "East"):
        wt, H = hist[d]
        sel = np.where(f.direction == d)[0]
        wi = pd.Index(wt).get_indexer(pd.DatetimeIndex(f.issue_utc.iloc[sel]))
        ok = wi >= 0
        hk[sel[ok]] = H[wi[ok], f.kS.to_numpy()[sel[ok]]]
    f["hist_utc"] = pd.to_datetime(hk).tz_localize("UTC")
    S = snap.set_index(["issue_utc", "direction", "vid"])
    me = S.reindex(pd.MultiIndex.from_frame(f[["issue_utc", "direction", "vid"]]))
    f["case_progress"] = me.progress.to_numpy()
    ld = S.reindex(pd.MultiIndex.from_arrays([f.issue_utc, f.direction, f.prev_vid.astype(object)]))
    f["leader_in_state"] = ld.progress.notna().to_numpy()
    f["leader_k_last"] = ld.k_last.to_numpy()
    f["leader_progress"] = ld.progress.to_numpy()
    # the simulator's nearest leader: the closest bus ahead in the state whose pattern reaches the stop
    lead_vid, lead_pid, lead_t = [None] * len(f), [None] * len(f), [pd.NaT] * len(f)
    groups = snap.groupby(["issue_utc", "direction"], sort=False).indices
    pv, kv, prog, vv, pidv, tv = (snap.progress.to_numpy(), snap.k_last.to_numpy(), snap.progress.to_numpy(),
                                  snap.vid.to_numpy(), snap.pid.to_numpy(), snap.t_utc.to_numpy())
    for i, r in enumerate(f[["issue_utc", "direction", "vid", "case_progress", "kS"]].itertuples(index=False)):
        ix = groups.get((r.issue_utc, r.direction))
        if ix is None:
            continue
        a = ix[(vv[ix] != r.vid) & (prog[ix] > r.case_progress) & (prog[ix] < r.kS) & (kv[ix] >= r.kS)]
        if len(a):
            b = a[np.argmin(prog[a])]
            lead_vid[i], lead_pid[i], lead_t[i] = vv[b], pidv[b], tv[b]
    f["sim_leader"], f["sim_leader_pid"] = lead_vid, lead_pid
    f["sim_leader_t"] = pd.to_datetime(pd.Series(lead_t, dtype="object"), utc=True)
    return f


def classify_low(f, P, tr, other, end_lon):
    """Why the realized headway came out shorter than the simulator expected: where the
    realized leader was at the issue time."""
    end_ft = tr.groupby("pid").end_ft.first().to_dict()
    oth = {v: (g.t_utc.to_numpy(dtype="datetime64[ns]").astype("int64") / 1e9, g.rt.to_numpy())
           for v, g in other.sort_values("t_utc").groupby("vid")}
    route_ends = {"West": [end_lon.get("1612", np.nan), end_lon.get("3501", np.nan)],
                  "East": [end_lon.get("1599", np.nan), end_lon.get("3498", np.nan)]}
    first = {}
    for vid, g in P.items():
        for bl in np.unique(g["block"]):
            if bl:
                first.setdefault(bl, []).append((g["t"][g["block"] == bl].min(), vid))
    blk_first = {(bl, v): any(u != v and 0 < t0 - tb < 6 * 3600 for tb, u in lst)
                 for bl, lst in first.items() for t0, v in lst}
    tol = pd.Timedelta(minutes=TOL_MIN)
    out = []
    for r in f.itertuples(index=False):
        if not isinstance(r.prev_vid, str):
            out.append("ambiguous: no leader recorded")
        elif r.leader_in_state:
            if r.leader_k_last < r.kS:
                out.append("sim: leader tracked on a pattern ending before the stop, then served it")
            elif r.leader_progress < r.case_progress:
                out.append("leapfrog: leader was behind the case bus and overtook it")
            else:
                out.append("sim: leader tracked ahead, the gap closed faster than simulated")
        elif r.prev_arr_utc <= r.issue_utc:          # the leader had passed the stop already
            if pd.isna(r.hist_utc) or r.hist_utc < r.prev_arr_utc - tol:
                out.append("tracking: the 5-min data missed the leader's passage before the issue time")
            elif r.hist_utc > r.prev_arr_utc + tol:
                out.append("tracking: the 5-min data put the last passage later than the 30-s pings")
            else:
                out.append("sim: leader already past, the case bus took less time than simulated")
        else:
            out.append(leader_origin(r.prev_vid, r.direction, r.issue_utc.value / 1e9, r.prev_arr_utc.value / 1e9,
                                     P, oth, end_ft, route_ends, blk_first))
    return pd.Series(out, index=f.index)


def classify_high(f, P, tr, sp, other, polls, end_lon):
    """Why the realized headway came out longer than the simulator expected: what happened
    to the bus the simulator had as the case bus's leader."""
    arr = pd.read_parquet(D / "arrivals_logger30_79.parquet", columns=["vid", "stpid", "arr_utc"])
    arr = arr[arr.stpid.isin(BD.TARGETS)].sort_values("arr_utc")
    spd = sp[sp.stpid.isin(BD.TARGETS)].set_index(["pid", "stpid"]).stop_pdist.to_dict()
    tol = pd.Timedelta(minutes=TOL_MIN)
    res = pd.Series(index=f.index, dtype=object)
    # no bus ahead in the state: the simulator's leader was the last passage it knew of
    nl = f.sim_leader.isna()
    a = f[nl]
    res[a.index] = np.select(
        [a.prev_arr_utc > a.issue_utc,
         a.hist_utc.isna() | (a.hist_utc < a.prev_arr_utc - tol),
         a.hist_utc > a.prev_arr_utc + tol],
        ["ambiguous: no bus ahead in the state, the realized leader came after the issue time",
         "tracking: the 5-min data missed the leader's passage before the issue time",
         "tracking: the 5-min data put the last passage later than the 30-s pings"],
        "sim: no bus ahead in the state, the case bus took longer than simulated")
    # a bus ahead in the state: did it reach the stop first?
    x = f[~nl].reset_index().rename(columns={"vid": "case_vid", "arr_utc": "case_arr"})
    x["vid"] = x.sim_leader
    x["t_from"] = x.sim_leader_t - pd.Timedelta(minutes=1)
    x = pd.merge_asof(x.sort_values("t_from"), arr.rename(columns={"arr_utc": "lead_arr"}), left_on="t_from",
                      right_on="lead_arr", by=["vid", "stpid"], direction="forward", tolerance=pd.Timedelta("180min"))
    first_ = x.lead_arr.notna() & (x.lead_arr <= x.case_arr)
    same = x.vid == x.prev_vid
    r1 = np.select([first_ & same, first_, x.lead_arr.notna()],
                   ["sim: the tracked leader reached the stop first, further ahead than simulated",
                    "sim: the tracked leader reached the stop first, another bus came between",
                    "leapfrog: the case bus passed the tracked leader before the stop"], "")
    x["r"] = r1
    # not recorded at the stop: follow the tracked leader from its state ping
    q = x[x.r == ""].copy()
    pid_, tat_, tgt_ = [], [], []
    for r in q.itertuples(index=False):
        g = P.get(r.vid)
        w = (np.where((g["t"] <= r.issue_utc.value / 1e9) & (g["dir"] == r.direction))[0]
             if g is not None else np.array([], int))
        if len(w) and (g["pid"][w[-1]], r.stpid) in spd:
            pid_.append(g["pid"][w[-1]])
            tat_.append(g["tat"][w[-1]])
            tgt_.append(spd[(g["pid"][w[-1]], r.stpid)])
        else:
            pid_.append(None)
            tat_.append(None)
            tgt_.append(np.nan)
    q["pid"], q["tatripid"], q["target_pdist"] = pid_, tat_, tgt_
    q["arr_utc"], q["headway_min"] = pd.NaT, np.nan
    ok = q.pid.notna()
    q.loc[~ok, "r"] = "ambiguous: tracked leader's latest ping is off the pattern"
    fq = follow(q[ok], P, tr, sp, other, polls, end_lon)
    q.loc[ok, "fsub"] = fq["sub"]
    q.loc[ok, "t_pass"] = fq["t_pass"] if "t_pass" in fq else np.nan
    q.loc[ok, "swap_vid"] = fq["swap_vid"] if "swap_vid" in fq else None
    served = q.fsub.fillna("").str.startswith("served")
    after = served & (q.t_pass > q.case_arr.astype("int64") / 1e9)
    q.loc[ok & served & ~after, "r"] = "truth: tracked leader served the stop first, its arrival was lost (" + \
        q.fsub.str.replace("served: ", "", regex=False) + ")"
    q.loc[ok & after, "r"] = "leapfrog: the case bus passed the tracked leader before the stop (unrecorded)"
    rest = ok & ~served
    q.loc[rest, "r"] = q.loc[rest, "fsub"]
    x.loc[q.index, "r"] = q.r
    x.loc[q.index, "follow_sub"] = q.fsub
    res[x["index"].to_numpy()] = x.r.to_numpy()
    if "prev_restored" in f:      # the recorded leader skipped a bus whose trip the parser dropped
        lost = f.prev_restored & (f.hw2 < f.headway_min - 0.5)
        res[lost] = "truth: a bus between the case bus and its recorded leader lost its whole trip to the parser"
    lead_arr = pd.Series(pd.NaT, index=f.index, dtype="datetime64[ns, UTC]")
    lead_arr[x["index"].to_numpy()] = x.lead_arr.to_numpy()
    return res, lead_arr


def group_of(reason):
    k = reason.split(":")[0].strip()
    if k in ("served", "terminal", "gap", "outage", "invalid"):
        return "tracking"
    for g in GROUP:
        if k.startswith(g):
            return GROUP[g]
    return "ambiguous"


# ------------------------------------------------------------------ summaries and examples

def trip_key(d):
    day = (d.issue_utc.dt.tz_convert(TZ) - pd.Timedelta(hours=3)).dt.strftime("%Y-%m-%d")
    return d.vid.astype(str) + "|" + d.pid.astype(str) + "|" + d.tatripid.astype(str) + "|" + day


def missing_summary(m):
    m = m.assign(group=m.cls.str.split(":").str[0], trip=trip_key(m))
    n = len(m)
    rows = []
    for level, col in [("group", "group"), ("class", "cls"), ("reason", "sub")]:
        t = m.groupby(col).agg(cases=("sub", "size"), bus_trips=("trip", "nunique"))
        t["share"] = t.cases / n
        for lead in sorted(m.lead.unique()):
            t[f"share_lead{lead}"] = m[m.lead == lead].groupby(col).size().reindex(t.index).fillna(0) / (m.lead == lead).sum()
        rows.append(t.reset_index().rename(columns={col: "label"}).assign(level=level))
    out = pd.concat(rows, ignore_index=True)
    return out[["level", "label", "cases", "share", "bus_trips"] + [c for c in out.columns if c.startswith("share_lead")]]


def by_state(c, m):
    """Issue-time state of the missing cases by class, against the cases that kept an outcome:
    were the buses that short-turned or left service bunched when the forecast was issued?"""
    k = c[c.has_truth].assign(cls="kept: has an outcome")
    x = pd.concat([k, m[c.columns.tolist() + ["cls"]]], ignore_index=True)
    x["known"] = x.last_headway_min.notna()
    x["bunched_last"] = x.last_headway_min < 2
    x["close_ahead"] = x.gap_ahead_ft < 2000
    g = x.groupby("cls")
    out = pd.DataFrame(dict(cases=g.size(), last_headway_known=g.known.mean(),
                            last_headway_under_2min=x[x.known].groupby("cls").bunched_last.mean(),
                            median_gap_ahead_ft=g.gap_ahead_ft.median(),
                            gap_ahead_under_2000ft=x[x.gap_ahead_ft.notna()].groupby("cls").close_ahead.mean()))
    return out.reset_index()


def restored_summary(cc):
    kept = cc[cc.has_truth]
    same = kept[(kept.arr2 == kept.arr_utc) & kept.has2]
    rec = cc[~cc.has_truth & cc.has2]
    rows = []
    for lead in [None] + sorted(cc.lead.unique()):
        k = kept if lead is None else kept[kept.lead == lead]
        s = same if lead is None else same[same.lead == lead]
        r = rec if lead is None else rec[rec.lead == lead]
        both = pd.concat([s.hw2, r.hw2])
        rows.append(dict(lead="all" if lead is None else int(lead), kept_cases=len(k),
                         kept_headway_changed=int(((s.hw2 - s.headway_min).abs() > 1e-6).sum()),
                         kept_flipped_to_bunched=int(((s.headway_min >= 2) & (s.hw2 < 2)).sum()),
                         kept_flipped_to_not=int(((s.headway_min < 2) & (s.hw2 >= 2)).sum()),
                         bunched_share_frozen=(k.headway_min < 2).mean(),
                         bunched_share_kept_restored=(s.hw2 < 2).mean(),
                         missing_cases_recovered=len(r), bunched_share_recovered=(r.hw2 < 2).mean(),
                         bunched_share_all_restored=(both < 2).mean()))
    return pd.DataFrame(rows)


def tails_summary(f):
    rows = []
    for side, col in [("low", "low_reason"), ("high", "high_reason")]:
        g = f.assign(group=f[col].map(group_of), in_tail=f.pit_tail == side)
        n_tail = g.in_tail.sum()
        for level, by in [("group", "group"), ("reason", col)]:
            t = g.groupby(by).agg(cases=("in_tail", "size"), in_tail=("in_tail", "sum"), tail_rate=("in_tail", "mean"))
            t["share_of_tail"] = t.in_tail / n_tail
            t["excess_over_10pct"] = t.in_tail - 0.1 * t.cases
            for lead in sorted(f.lead.unique()):
                gl = g[g.lead == lead]
                t[f"tail_rate_lead{lead}"] = gl.groupby(by).in_tail.mean().reindex(t.index)
            rows.append(t.reset_index().rename(columns={by: "label"}).assign(side=side, level=level))
    out = pd.concat(rows, ignore_index=True)
    first = ["side", "level", "label", "cases", "in_tail", "tail_rate", "share_of_tail", "excess_over_10pct"]
    return out[first + [c for c in out.columns if c not in first]]


def timeline(P, vid, t0, t1):
    """A bus's 30-s pings between two times, keeping changes, gaps, backward jumps and every
    tenth ping."""
    g = P[vid]
    w = np.where((g["t"] >= t0) & (g["t"] <= t1))[0]
    out = []
    for n_, i in enumerate(w):
        chg = n_ == 0 or n_ == len(w) - 1 or i == 0 or any(g[k][i] != g[k][i - 1] for k in ("pid", "tat", "block", "dir"))
        gap = i > 0 and g["t"][i] - g["t"][i - 1] > 120
        gap_next = i + 1 < len(g["t"]) and g["t"][i + 1] - g["t"][i] > 120
        back = i > 0 and g["pid"][i] == g["pid"][i - 1] and g["pdist"][i] < g["pdist"][i - 1] - 300
        if chg or gap or gap_next or back or n_ % 10 == 0:
            ts = pd.Timestamp(g["t"][i], unit="s", tz="UTC").tz_convert(TZ).strftime("%H:%M:%S")
            note = ("  <- " + ", ".join(s for s, b in [("gap before", gap), ("gap after", gap_next),
                                                         ("backward jump", back)] if b)) if (gap or gap_next or back) else ""
            out.append(f"    {ts}  pid {g['pid'][i]:>5} {g['dir'][i]:<4} pdist {g['pdist'][i]:>7.0f}  "
                       f"{cross_street(g['lon'][i]):<18} block {g['block'][i]}{note}")
    return out


def schedule_check():
    """Trips per pattern per day, timetable against logger: are the garage pull-outs and
    turn-backs scheduled? The logger's trip ids don't match GTFS trip ids, so this compares
    counts. Nov 10 - Dec 7 (one GTFS feed), Thanksgiving and the day after left out."""
    import zipfile
    z = zipfile.ZipFile(path("data") / "gtfs/live/google_transit_published_20261110.zip")
    trips = pd.read_csv(z.open("trips.txt"), dtype=str)
    trips = trips[trips.route_id == "79"].copy()
    trips["pid"] = trips.shape_id.str[3:].astype(int).astype(str)     # shape 68228322 -> pattern 28322
    cal = pd.read_csv(z.open("calendar.txt"), dtype=str).set_index("service_id")

    def daytype(sid):   # a service id that runs Mondays counts as a weekday, and so on
        r = cal.loc[sid]
        return "wkd" if r.monday == "1" else "sat" if r.saturday == "1" else "sun" if r.sunday == "1" else None

    trips["daytype"] = trips.service_id.map(daytype)
    sched = trips.dropna(subset=["daytype"]).groupby(["pid", "daytype"]).size().unstack(fill_value=0)
    p = pd.read_parquet(D / "pings_logger30_79.parquet", columns=["t_utc", "pid", "origtatripno"])
    svc = p.t_utc.dt.tz_convert(TZ) - pd.Timedelta(hours=3)
    p["day"] = svc.dt.strftime("%Y-%m-%d")
    p["daytype"] = np.select([svc.dt.dayofweek == 6, svc.dt.dayofweek == 5], ["sun", "sat"], "wkd")
    p = p[(p.day >= "2026-11-10") & (p.day <= LIVE[1]) & ~p.day.isin(["2026-11-26", "2026-11-27"])]
    n_days = p.drop_duplicates("day").groupby("daytype").size()
    obs = p.drop_duplicates(["day", "pid", "origtatripno"]).groupby(["pid", "daytype"]).size().unstack(fill_value=0)
    obs = obs / n_days.reindex(obs.columns).to_numpy()
    out = sched.add_suffix("_scheduled").join(obs.add_suffix("_observed"), how="outer").fillna(0)
    cols = [f"{d}_{k}" for d in ("wkd", "sat", "sun") for k in ("scheduled", "observed")]
    return out.reindex(columns=cols, fill_value=0).sort_values("wkd_scheduled", ascending=False).reset_index()


EXAMPLES = [  # (title, vid, issue time local, stop id, minutes of timeline before / after the issue time)
    ("Parser drop (tracking): the bus served the stop, its whole trip was discarded", "8147",
     "2026-11-30 17:35", "2794", 5, 60),
    ("Short-turn (operations): turned back at the Red Line and joined a westbound trip", "8695",
     "2026-11-03 01:15", "2785", 5, 30),
    ("Left service (operations): sat at Pulaski, then ran route 53A", "8697", "2026-11-26 18:25", "2762", 15, 45),
    ("Plain tracking gap: silent from the Red Line, reappeared at Ford City on the same block", "8946",
     "2026-11-14 15:05", "2670", 5, 65),
]


def examples(m, P, f):
    lines = []
    for title, vid, t_loc, stpid, before, after in EXAMPLES:
        ti = pd.Timestamp(t_loc, tz=TZ).tz_convert("UTC")
        sel = m[(m.vid == vid) & (m.issue_utc == ti)]
        if stpid:
            sel = sel[sel.stpid == stpid]
        lines.append(f"== {title}")
        if sel.empty:
            lines.append("   (case not found)")
            continue
        r = sel.sort_values("lead").iloc[0]
        lines.append(f"   case: bus {vid}, issued {t_loc} local, pattern {r.pid} {r.direction}, target {r.stop_name} "
                     f"(stop {r.stpid}), lead {r.lead} min, last known headway {r.last_headway_min:.1f} min")
        lines.append(f"   classified: {r['sub']}")
        t0 = ti.value / 1e9 - before * 60
        lines += timeline(P, vid, t0, ti.value / 1e9 + after * 60)
    # one tail case of each kind, the first in time with an operations reason
    for side, col, words in [("low", "low_reason", ("insertion", "short-turn")),
                             ("high", "high_reason", ("short-turn", "left"))]:
        x = f[(f.pit_tail == side) & f[col].str.split(":").str[0].isin(words)].sort_values("issue_utc")
        if x.empty:
            continue
        r = x.iloc[len(x) // 2]
        ti = r.issue_utc
        who = r.prev_vid if side == "low" else r.sim_leader
        lines.append(f"== Dwell {side} tail: {r[col]}")
        lines.append(f"   case: bus {r.vid}, issued {ti.tz_convert(TZ):%a %b %d %H:%M} local, target stop {r.stpid}, "
                     f"lead {r.lead} min, pit {r.pit:.3f}, realized headway {r.headway_min:.1f} min, "
                     f"ensemble median {r.h_sim_median:.1f} min; realized leader {r.prev_vid}, "
                     f"simulator's leader {r.sim_leader}")
        lines.append(f"   timeline of bus {who}:")
        lines += timeline(P, who, ti.value / 1e9 - 40 * 60, ti.value / 1e9 + 40 * 60)
        lines.append(f"   timeline of the case bus {r.vid}:")
        lines += timeline(P, r.vid, ti.value / 1e9 - 5 * 60, r.arr_utc.value / 1e9 + 120)
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", help="folder to keep the logger read in (outside the project); reused if present")
    ap.add_argument("--out", default=str(RES), help="where to write the outputs (default results/)")
    a = ap.parse_args()
    out = Path(a.out)
    sp = pd.read_csv(D / "stop_pdist_79.csv", dtype={"pid": str, "stpid": str})
    log("reading the logger (read-only)")
    a79, other, polls = read_logger(a.cache)
    log(f"{len(a79):,} route-79 vehicle rows, {len(polls):,} polls")
    p, tr = parser_trips(sp)
    log(f"{len(tr):,} parser trips, {tr.dropped.sum():,} dropped whole for a backward jump over 300 ft")
    c = live_candidates(sp)
    m = c[~c.has_truth].copy()
    log(f"{len(c):,} live candidate cases, {len(m):,} without an outcome ({len(m) / len(c):.2%})")
    P = ping_tables(p, a79, sp)
    end_lon = pattern_end_lon(p, tr)
    m = m.join(follow(m, P, tr, sp, other, polls, end_lon))
    log("missing cases classified")
    cc, ra, comb = restore(c, m, p, tr, sp)
    m = m.merge(cc[["issue_utc", "vid", "stpid", "lead", "arr2", "hw2", "has2"]].rename(
        columns={"arr2": "restored_arr_utc", "hw2": "restored_headway_min", "has2": "restored_has_outcome"}),
        on=["issue_utc", "vid", "stpid", "lead"], how="left", validate="one_to_one")
    log(f"{ra.trip.nunique():,} dropped trips re-interpolated, {len(ra):,} target arrivals")
    f = tail_cases()
    f = f.merge(cc[KEY + ["prev_restored", "hw2"]], on=KEY, how="left", validate="one_to_one")
    f["prev_restored"] = f.prev_restored.astype("boolean").fillna(False).astype(bool)
    f["low_reason"] = classify_low(f, P, tr, other, end_lon)
    f["high_reason"], f["sim_leader_arr_utc"] = classify_high(f, P, tr, sp, other, polls, end_lon)
    f = f.rename(columns={"hw2": "restored_headway_min", "prev_restored": "leader_skipped_dropped_bus"})
    log("dwell tail cases classified")

    out.mkdir(parents=True, exist_ok=True)
    m.to_parquet(out / "ops_missing_cases.parquet", index=False)
    missing_summary(m).to_csv(out / "ops_missing_summary.csv", index=False, float_format="%.4f")
    by_state(c, m).to_csv(out / "ops_missing_by_state.csv", index=False, float_format="%.4f")
    restored_summary(cc).to_csv(out / "ops_restored_outcomes.csv", index=False, float_format="%.4f")
    f.drop(columns=["sim_leader_t"]).to_parquet(out / "ops_dwell_tails.parquet", index=False)
    tails_summary(f).to_csv(out / "ops_dwell_tails_summary.csv", index=False, float_format="%.4f")
    (out / "ops_examples.txt").write_text(examples(m, P, f), encoding="utf-8")
    schedule_check().to_csv(out / "ops_schedule_check.csv", index=False, float_format="%.1f")
    log(f"wrote {out}/ops_*")


if __name__ == "__main__":
    main()
