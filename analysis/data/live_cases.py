"""
Forecast cases built from the logger: the live period, and the test week again.

    python -m analysis.data.live_cases

Same recipe as build_dataset.cases(), applied to logger data (decision F5):

  inputs    the thinned logger (one snapshot per 5 minutes, minute timestamps),
            so the model sees what it was trained on
  outcome   the bus's arrival at the target in the 30-s logger (truth), plus the
            same from the thinned data ("archive-like" truth) for comparison
  lead      the frozen expected-travel-time profile (training archive only)
  schedule  the GTFS version in effect that day: CTA published a new one on
            Nov 10 (covers Oct 29 - Dec 31), used from Nov 10 on
  weather   Midway visibility, latest observation at or before issue time

Splits: 'test_logger' = Oct 24-30 (to compare with the archive-built test
week), 'live' = Nov 3 - Dec 7 (the model was pushed Nov 2, 23:43 UTC).

Writes data/derived/cases_live_79.parquet, schedule_live_79.parquet,
weather_live.parquet, embedding_thinned_79.parquet. No frozen file is touched.
"""

import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401


from analysis.data import build_dataset as BD  # noqa: E402

D = path("data") / "derived"
TZ = BD.TZ
ROUTE = BD.ROUTE
GTFS_OLD = path("data") / "gtfs/history/5e71fa8fce816d00887722920f70d53c438d5686.zip"  # covers to Nov 30
GTFS_NEW = path("data") / "gtfs/live/google_transit_published_20261110.zip"           # Oct 29 - Dec 31
NEW_FROM = "2026-11-10"
FIRST, LAST = "2026-10-24", "2026-12-07"


def split_of(local):
    d = local.dt.strftime("%Y-%m-%d")
    s = pd.Series("other", index=local.index, dtype=object)
    s[(d >= "2026-10-24") & (d <= "2026-10-30")] = "test_logger"
    s[(d >= "2026-11-03") & (d <= LAST)] = "live"
    return s


def schedule_live():
    days = pd.date_range(FIRST, LAST).strftime("%Y-%m-%d")
    loaded, rows = {}, []
    for day in days:
        path = GTFS_NEW if day >= NEW_FROM else GTFS_OLD
        if path not in loaded:
            loaded[path] = BD.load_version(path)
        st, cal, exc = loaded[path]
        ts = pd.Timestamp(day)
        ymd = ts.strftime("%Y%m%d")
        active = set(cal[(cal.start_date <= ymd) & (cal.end_date >= ymd)
                         & (cal[ts.day_name().lower()] == "1")].service_id)
        e = exc[exc.date == ymd]
        active |= set(e[e.exception_type == "1"].service_id)
        active -= set(e[e.exception_type == "2"].service_id)
        d = st[st.service_id.isin(active)]
        if d.empty:
            print("no route 79 service in GTFS for", day)
            continue
        rows.append(d.groupby(["stop_id", "hour"]).secs.apply(BD.median_gap).rename("sched_headway_min")
                    .reset_index().assign(service_date=day, gtfs=path.stem[:12]))
    out = pd.concat(rows, ignore_index=True).rename(columns={"stop_id": "stpid"}).dropna(
        subset=["sched_headway_min"])
    out.to_parquet(D / "schedule_live_79.parquet", index=False)
    print(f"schedule: {out.service_date.nunique()} days, median {out.sched_headway_min.median():.1f} min",
          flush=True)
    return out


def weather_live():
    q = [("station", "MDW"), ("data", "vsby"), ("year1", 2026), ("month1", 10), ("day1", 20),
         ("year2", 2026), ("month2", 12), ("day2", 9), ("tz", "Etc/UTC"), ("format", "onlycomma"),
         ("latlon", "no"), ("missing", "null"), ("report_type", "3"), ("report_type", "4")]
    url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers={"User-Agent": "ece5694-project2/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
        w = pd.read_csv(r, na_values="null")
    w["wx_utc"] = pd.to_datetime(w.valid, utc=True)
    w = w[["wx_utc", "vsby"]].sort_values("wx_utc").drop_duplicates("wx_utc")
    w.to_parquet(D / "weather_live.parquet", index=False)
    print(f"weather: {len(w):,} observations to {w.wx_utc.max():%Y-%m-%d %H:%M}", flush=True)
    return w


def embedding_thinned(h):
    """analogs.embedding() on the thinned logger headways (same steps)."""
    h = h[h.headway_valid]
    e = pd.DataFrame({"trip": h.trip.to_numpy(),
                      "vid": pd.to_numeric(h.vid, errors="coerce").fillna(-1).astype("int32").to_numpy(),
                      "known_utc": (h.arr_utc + pd.to_timedelta(h.bracket_s, unit="s")).to_numpy(),
                      "h0": h.headway_min.astype("float32").to_numpy()})
    e = e.sort_values(["trip", "known_utc"], kind="stable")
    g = e.groupby("trip", sort=False).h0
    e["h1"] = g.shift(1)
    e["h2"] = g.shift(2)
    e = e.drop(columns="trip").sort_values("known_utc", kind="stable").reset_index(drop=True)
    if e.known_utc.dt.tz is None:
        e["known_utc"] = e.known_utc.dt.tz_localize("UTC")
    e.to_parquet(D / "embedding_thinned_79.parquet", index=False)
    return e


def main():
    t0 = time.time()
    sp = pd.read_csv(D / f"stop_pdist_{ROUTE}.csv", dtype={"pid": str, "stpid": str})
    # Frozen expected-time profile: training archive only, as in build_dataset.cases().
    ha = pd.read_parquet(D / f"headways_archive_{ROUTE}.parquet",
                         columns=["trip", "pid", "stop_seq", "arr_utc", "arr_local"])
    prof = BD.expected_time_profile(ha, sp)
    del ha
    print(f"profile from training archive ({time.time() - t0:.0f}s)", flush=True)

    pings = pd.read_parquet(D / f"pings_thinned_{ROUTE}.parquet")
    hcols = ["trip", "vid", "pid", "tatripid", "stpid", "arr_utc", "bracket_s", "headway_min",
             "headway_valid", "bunched", "service_date"]
    h_in = pd.read_parquet(D / f"headways_thinned_{ROUTE}.parquet", columns=hcols)
    h_true = pd.read_parquet(D / f"headways_logger30_{ROUTE}.parquet", columns=hcols[1:])
    embedding_thinned(h_in)

    direction = sp.drop_duplicates("pid").set_index("pid").direction
    pings = pings[pings.pid.isin(direction.index)].copy()
    pings["direction"] = pings.pid.map(direction)
    pings["issue_utc"] = pings.t_utc.dt.floor(BD.SLOT) + pd.Timedelta(BD.SLOT)
    pings = pings.sort_values("t_utc").drop_duplicates(["vid", "issue_utc"], keep="last")
    sign = np.where(pings.direction == "East", 1.0, -1.0)
    pings["pos_ft"] = sign * pings.lon * 364_000 * np.cos(np.radians(41.75))
    pings = pings.sort_values(["issue_utc", "direction", "pos_ft"])
    g = pings.groupby(["issue_utc", "direction"], sort=False)
    pings["gap_ahead_ft"] = g.pos_ft.shift(-1) - pings.pos_ft
    pings["gap_behind_ft"] = pings.pos_ft - g.pos_ft.shift(1)
    pings["buses_in_direction"] = g.vid.transform("size")

    known = h_in[h_in.headway_valid].assign(
        known_utc=lambda d: d.arr_utc + pd.to_timedelta(d.bracket_s, unit="s"))
    known = known.sort_values("known_utc")[["vid", "known_utc", "headway_min"]]
    pings = pd.merge_asof(pings.sort_values("issue_utc"), known.rename(
        columns={"headway_min": "last_headway_min"}), left_on="issue_utc", right_on="known_utc",
        by="vid", tolerance=pd.Timedelta("30min"), allow_exact_matches=True)
    pings["last_headway_age_min"] = (pings.issue_utc - pings.known_utc).dt.total_seconds() / 60

    loc = pings.issue_utc.dt.tz_convert(TZ)
    pings["hour"] = loc.dt.hour
    pings["dow"] = loc.dt.dayofweek
    pings["daytype"] = np.select([pings.dow == 6, pings.dow == 5], ["sun", "sat"], "wkd")
    pings["split"] = split_of(loc)
    pings = pings[pings.split != "other"]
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
    c["ping_age_min"] = (c.issue_utc - c.t_utc).dt.total_seconds() / 60
    c["expected_min"] = c.expected_min - c.ping_age_min
    c["lead"] = np.nan
    for lead, (lo, hi) in BD.LEADS.items():
        c.loc[c.expected_min.between(lo, hi, inclusive="left"), "lead"] = lead
    c = c.dropna(subset=["lead"])
    c["lead"] = c.lead.astype(int)
    c["tatripid"] = c.tatripid.astype(str)
    n0 = len(c)

    def outcome(c, h, suffix):
        h = h.assign(tatripid=h.tatripid.astype(str)).sort_values("arr_utc")
        h = h.rename(columns={k: k + suffix for k in ("arr_utc", "headway_min", "headway_valid",
                                                       "bunched", "bracket_s", "service_date")})
        return pd.merge_asof(c.sort_values("issue_utc"), h, left_on="issue_utc", right_on="arr_utc" + suffix,
                             by=["vid", "stpid", "pid", "tatripid"], direction="forward",
                             allow_exact_matches=False, tolerance=pd.Timedelta("120min"))

    c = outcome(c, h_true, "")
    c = outcome(c, h_in.drop(columns="trip"), "_thinned")
    c["has_truth"] = c.arr_utc.notna() & c.headway_valid.fillna(False).astype(bool)
    c["has_thinned"] = c.arr_utc_thinned.notna() & c.headway_valid_thinned.fillna(False).astype(bool)
    miss = c.groupby(["split", "lead"]).agg(no_truth=("has_truth", lambda s: 1 - s.mean()),
                                            no_thinned=("has_thinned", lambda s: 1 - s.mean()))
    print(f"{n0:,} candidate cases; share without a valid outcome:\n{miss.round(3).to_string()}",
          flush=True)
    c = c[c.has_truth | c.has_thinned].copy()
    # Service day and target hour from what the bus was expected to do, not the outcome.
    c["service_date"] = (c.issue_utc.dt.tz_convert(TZ) - pd.Timedelta(hours=3)).dt.strftime("%Y-%m-%d")
    c["target_hour"] = (c.issue_utc + pd.to_timedelta(c.expected_min, unit="m")).dt.tz_convert(TZ).dt.hour
    sched = schedule_live().rename(columns={"hour": "target_hour"})
    c = c.merge(sched[["stpid", "target_hour", "service_date", "sched_headway_min"]],
                how="left", on=["stpid", "target_hour", "service_date"])
    w = weather_live()
    c = pd.merge_asof(c.sort_values("issue_utc"), w, left_on="issue_utc", right_on="wx_utc",
                      direction="backward", tolerance=pd.Timedelta("3h"))
    c["miles_from_start"] = c.pdist / 5280
    c["target_miles_from_start"] = c.target_pdist / 5280
    keep = ["split", "service_date", "issue_utc", "lead", "expected_min", "ping_age_min", "vid", "pid",
            "tatripid", "direction", "stpid", "stop_name", "hour", "dow", "daytype", "pdist", "target_pdist",
            "miles_from_start", "target_miles_from_start", "gap_ahead_ft", "gap_behind_ft",
            "buses_in_direction", "last_headway_min", "last_headway_age_min", "sched_headway_min", "vsby",
            "has_truth", "arr_utc", "headway_min", "has_thinned", "arr_utc_thinned", "headway_min_thinned"]
    c = c[keep]
    ok = c.has_truth
    assert (c.arr_utc[ok] > c.issue_utc[ok]).all()
    assert (c.last_headway_age_min.dropna() >= 0).all()
    c.to_parquet(D / f"cases_live_{ROUTE}.parquet", index=False)
    t = c.groupby(["split", "lead"]).agg(cases=("lead", "size"), days=("service_date", "nunique"),
                                         bunched_truth=("headway_min", lambda s: (s < 2).mean()),
                                         bunched_thinned=("headway_min_thinned", lambda s: (s < 2).mean()))
    print(t.round(3).to_string())
    print("missing inputs:", c[["gap_ahead_ft", "last_headway_min", "sched_headway_min", "vsby"]]
          .isna().mean().round(3).to_dict())
    print(f"leakage checks passed ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
