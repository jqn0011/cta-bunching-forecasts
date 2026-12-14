"""
Does route shape affect bunching? Shape and bunching for every CTA bus route.

Shape, per route (from its two busiest patterns, rebuilt from bus pings):
    length_mi        pattern length
    endpoint_ratio   straight-line start-to-end distance / length
                     (~1 straight line, ~0 returns to where it started)
    compactness      4*pi*area / perimeter^2 of the round trip (outbound then
                     return, closed): 1 = circle, ~0 = out and back on one street
    turn_deg_per_mi  total turning per mile (how twisty)

Bunching, per route: relative bunching (headway < 1/3 of the usual headway at
that checkpoint and hour), at checkpoints every 5% of each pattern, weekdays
06:00-20:00, September 2026 (training period only; October stays untouched).

Output: ../data/derived/geometry/route_shapes.csv
"""

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401


from collect import parse_arrivals as P  # noqa: E402

OUT = path("data") / "derived/geometry"
START, END = "2026-09-01", "2026-10-01"


STEP = 0.05   # checkpoints every 5% of a pattern's length


def main_patterns(p):
    """Each route's patterns that carry real service (>=15% of the route's pings)."""
    n = p.groupby(["rt", "pid"]).size().rename("n").reset_index()
    n["share"] = n.n / n.groupby("rt").n.transform("sum")
    return n[n.share >= 0.15]


def checkpoints(p, pats):
    """Evenly spaced pseudo-stops along each pattern, so routes of any length compare by fraction of trip."""
    rows = []
    for _, r in pats.iterrows():
        d = p[p.pid == r.pid]
        length = d.pdist.quantile(0.99)
        for k, frac in enumerate(np.arange(0, 1 + 1e-9, STEP)):
            rows.append(dict(rt=r.rt, pid=r.pid, direction=r.pid, stpid=f"{r.pid}_{k:02d}",
                             stop_name=f"{frac:.0%}", stop_seq=k + 1, frac=round(frac, 2),
                             stop_pdist=frac * length, length_mi=length / 5280))
    return pd.DataFrame(rows)


def headways(arr):
    """Weekday 6 am-8 pm headways at each checkpoint, bunched two ways: under 2 min, and under
    1/3 of the usual (median) headway for that checkpoint and hour."""
    a = arr.sort_values(["stpid", "arr_utc"]).copy()
    g = a.groupby("stpid")
    a["prev_vid"] = g.vid.shift()
    a["h"] = g.arr_utc.diff().dt.total_seconds() / 60
    a = a[(a.h > 0) & (a.h <= 60) & (a.prev_vid != a.vid)]
    loc = a.arr_utc.dt.tz_convert(P.TZ)
    a["hour"] = loc.dt.hour
    a = a[(loc.dt.dayofweek < 5) & a.hour.between(6, 19)]
    a["typical"] = a.groupby(["stpid", "hour"]).h.transform("median")
    a["bunched_abs"] = a.h < 2
    a["bunched_rel"] = a.h < a.typical / 3
    return a


def load_pings():
    parts = []
    for f in sorted(glob.glob(str(path("archive") / "2026-09-*.csv.gz"))):
        day = pd.Timestamp(Path(f).name[:10])
        if day.dayofweek >= 5:
            continue
        parts.append(pd.read_csv(f, dtype=str, usecols=["vid", "tmstmp", "lat", "lon", "pid", "rt",
                                                         "pdist", "tatripid", "origtatripno", "des"]))
    a = pd.concat(parts, ignore_index=True)
    a["t_local"] = pd.to_datetime(a.tmstmp, format="%Y%m%d %H:%M") + pd.Timedelta(seconds=30)
    rt = a.rt.to_numpy()
    p = P.finish_pings(a, "archive")
    p["rt"] = rt[p.index] if len(rt) == len(a) else a.loc[p.index, "rt"].to_numpy()
    return p


def geometry(p, pid):
    d = p[p.pid == pid]
    g = d.groupby((d.pdist // 200) * 200)[["lat", "lon"]].median()
    lat0 = g.lat.mean()
    x = np.radians(g.lon.to_numpy()) * 6_371_000 * np.cos(np.radians(lat0))
    y = np.radians(g.lat.to_numpy()) * 6_371_000
    return np.stack([x, y], 1)


def path_len(xy):
    return np.hypot(*np.diff(xy, axis=0).T).sum()


def turning(xy):
    v = np.diff(xy, axis=0)
    v = v[np.hypot(*v.T) > 30]  # ignore jitter between nearly identical points
    ang = np.arctan2(v[:, 1], v[:, 0])
    dturn = np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi)
    return np.degrees(dturn[dturn > np.radians(20)].sum())  # count real turns only


def shape_row(p, rt, pids):
    geos = [geometry(p, pid) for pid in pids]
    lengths = [path_len(g) for g in geos]
    a = geos[0]
    endpoint_ratio = np.hypot(*(a[-1] - a[0])) / lengths[0]
    ring = np.vstack(geos) if len(geos) > 1 else a
    x, y = ring[:, 0], ring[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    perim = path_len(np.vstack([ring, ring[:1]]))
    return dict(rt=rt, n_patterns=len(pids), length_mi=lengths[0] / 1609.34,
                endpoint_ratio=endpoint_ratio, compactness=4 * np.pi * area / perim ** 2,
                turn_deg_per_mi=turning(a) / (lengths[0] / 1609.34))


def return_pair(p, g):
    """The busiest pattern plus the pattern that actually comes back: the one whose
    start is nearest the first one's end (and end nearest its start). Two busy
    patterns can be variants in the SAME direction (full trip + short-turn);
    pairing those builds a fake loop."""
    g = g.sort_values("n", ascending=False)
    first = g.pid.iloc[0]
    a = geometry(p, first)
    best, best_d = None, np.inf
    for pid in g.pid.iloc[1:]:
        b = geometry(p, pid)
        d = np.hypot(*(b[0] - a[-1])) + np.hypot(*(b[-1] - a[0]))
        if d < best_d:
            best, best_d = pid, d
    # Accept only a genuine return trip (both ends within ~0.75 mi).
    return [first] + ([best] if best is not None and best_d < 2400 else [])


def route_shapes_table(p, pats):
    return pd.DataFrame([shape_row(p, rt, return_pair(p, g)) for rt, g in pats.groupby("rt")])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_pings()
    print(f"{len(p):,} pings, {p.rt.nunique()} routes", flush=True)
    pats = main_patterns(p)
    shapes = route_shapes_table(p, pats)

    rows = []
    for i, (rt, g) in enumerate(pats.groupby("rt")):
        pp = p[p.pid.isin(g.pid)]
        cp = checkpoints(pp, g)
        try:
            arr = P.arrivals(pp, cp)
        except ValueError:
            continue
        h = headways(arr).merge(cp[["stpid", "frac", "length_mi"]], on="stpid")
        if len(h) < 500:
            continue
        rows.append(dict(
            rt=rt, headways=len(h), median_headway=h.h.median(),
            bunched=h.bunched_rel.mean(),
            bunched_start=h[h.frac <= 0.15].bunched_rel.mean(),
            bunched_end=h[(h.frac >= 0.75) & (h.frac < 1.0)].bunched_rel.mean(),
            # growth per mile over the first 3 miles (or the whole trip if shorter)
            growth_per_mi=np.polyfit(h.frac * h.length_mi, h.bunched_rel.astype(float), 1)[0]
            if h.length_mi.iloc[0] > 0.5 else np.nan))
        if i % 20 == 0:
            print(f"  {i} routes done", flush=True)
    b = pd.DataFrame(rows)
    out = shapes.merge(b, on="rt")
    out.to_csv(OUT / "route_shapes.csv", index=False)
    print(f"\n{len(out)} routes with shape and bunching -> route_shapes.csv")
    print(out.sort_values("compactness", ascending=False).head(12).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
