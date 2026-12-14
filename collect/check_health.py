"""
Day-one sanity check on the logger output. Run this after the first 24 hours --
not after three weeks.

Usage:  python check_health.py [cta_raw.sqlite]     (default: [paths] logger_db in config.toml)
Opens the database read-only, so it is safe to run while the logger is writing.

Checks, in the order they tend to fail:
  1. Are requests landing at all, and what does the API say in its own errors?
  2. Is the timestamp resolution actually seconds (tmres=s honored with rt)?
  3. Are there polling gaps, and when?
  4. Does psgld carry real passenger-load values or only N/A?
  5. Is the coverage pattern plausible (vehicles by hour, overnight dropout)?
"""

import collections
import gzip
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import path  # noqa: E402

DB = sys.argv[1] if len(sys.argv) > 1 else str(path("logger_db"))


def rows(conn, sql, args=()):
    return conn.execute(sql, args).fetchall()


def main():
    conn = sqlite3.connect(f"file:{Path(DB).resolve().as_posix()}?mode=ro", uri=True)

    print("=== 1. request volume and failures ===")
    for ep, n, ok, bad in rows(conn, """
        SELECT endpoint, COUNT(*), SUM(ok), SUM(CASE WHEN ok=0 THEN 1 ELSE 0 END)
        FROM raw_poll GROUP BY endpoint"""):
        print(f"{ep:<16} {n:>7} calls   {ok:>7} with body   {bad:>5} failed")
    for f, n in rows(conn, """
        SELECT failure, COUNT(*) FROM raw_poll WHERE ok=0
        GROUP BY failure ORDER BY 2 DESC LIMIT 10"""):
        print(f"  failure: {f}  x{n}")

    print("\n=== 2. API-reported errors (inside successful HTTP responses) ===")
    api_errors = collections.Counter()
    tmstmp_len = collections.Counter()
    psgld = collections.Counter()
    vehicles_by_hour = collections.Counter()
    seen = 0

    for (ts, blob) in rows(conn, """
        SELECT requested_at, body_gz FROM raw_poll
        WHERE endpoint='getvehicles' AND ok=1 ORDER BY id"""):
        seen += 1
        try:
            resp = json.loads(gzip.decompress(blob))["bustime-response"]
        except Exception as e:
            api_errors[f"unparseable: {type(e).__name__}"] += 1
            continue
        for err in resp.get("error", []):
            api_errors[err.get("msg", "?")] += 1
        vs = resp.get("vehicle", [])
        hour = ts[11:13]  # requested_at is UTC, so these hours are UTC (Chicago is UTC-5 or -6)
        vehicles_by_hour[hour] += len(vs)
        for v in vs:
            tmstmp_len[len(v.get("tmstmp", ""))] += 1
            psgld[v.get("psgld", "<absent>")] += 1

    for msg, n in api_errors.most_common(10):
        print(f"  {msg}  x{n}")
    if not api_errors:
        print("  none")

    print("\n=== 3. timestamp resolution ===")
    for length, n in sorted(tmstmp_len.items()):
        kind = {14: "minute (YYYYMMDD HH:MM)", 17: "SECOND (YYYYMMDD HH:MM:SS)"}.get(length, "?")
        print(f"  len={length} -> {kind}  x{n}")
    if 17 not in tmstmp_len and tmstmp_len:
        print("  WARNING: tmres=s is not being honored with the rt parameter.")
        print("  Fall back to interpolating crossings at minute resolution,")
        print("  and say so explicitly in the report's data section.")

    print("\n=== 4. passenger load (psgld) ===")
    for val, n in psgld.most_common():
        print(f"  {val:<12} x{n}")
    useful = sum(n for v, n in psgld.items() if v not in ("N/A", "<absent>"))
    if not useful:
        print("  WARNING: no usable load values. The bunching mechanism is not")
        print("  directly observable; infer loading from dwell time instead.")

    print("\n=== 5. polling gaps > 2x interval ===")
    times = [datetime.fromisoformat(t) for (t,) in rows(conn, """
        SELECT requested_at FROM raw_poll WHERE endpoint='getvehicles' ORDER BY id""")]
    gaps = []
    for a, b in zip(times, times[1:]):
        d = (b - a).total_seconds()
        if d > 70:  # more than about twice the 30-s interval
            gaps.append((a.isoformat(timespec="seconds"), round(d)))
    print(f"  {len(gaps)} gaps out of {max(len(times) - 1, 0)} intervals")
    for when, secs in gaps[:15]:
        print(f"    {when}  +{secs}s")

    print("\n=== 6. vehicles seen by UTC hour ===")
    for hour in sorted(vehicles_by_hour):
        n = vehicles_by_hour[hour]
        print(f"  {hour}:00  {n:>7}  {'#' * min(60, n // 50)}")

    print(f"\nparsed {seen} getvehicles responses from {DB}")


if __name__ == "__main__":
    main()
