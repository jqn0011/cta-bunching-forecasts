"""
Download CTA bus positions from the Mansueto Institute's StopWatch archive (built on
Chi Hack Night's Ghost Buses) and keep only the routes we need.

Source (public, no auth), one CSV per day, all routes, CTA's getvehicles every 5 min:
    <[urls] mansueto>/cta-stop-watch/full_day_data/YYYY-MM-DD.csv
Each row is one bus at one moment: vid (vehicle ID), tmstmp (Chicago local time, cut to the
minute), lat/lon, rt (route), pid (pattern ID: which exact path the bus is driving), pdist
(feet travelled along that pattern), and trip identifiers.

Each day is ~44 MB for all routes; we stream it, keep the requested routes, and
write one small gzipped CSV per day. Days already downloaded are skipped, so the
script is safe to stop and restart.

Usage:
    python download_archive.py                      # [dates] archive_ranges in config.toml
    python download_archive.py 2026-09-01 2026-10-30
    python download_archive.py 2026-09-01 2026-10-30 --routes 79,9
    python download_archive.py --routes all         # every route

Default route and output folder come from config.toml ([project] route, [paths] archive).
"""

import argparse
import csv
import gzip
import io
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import CFG, path, user_agent  # noqa: E402

BASE = f"{CFG['urls']['mansueto']}/cta-stop-watch/full_day_data"

# Recent season (main training) + the same months in the two years before.
DEFAULT_RANGES = [tuple(r) for r in CFG["dates"]["archive_ranges"]]


def days(start, end):
    d, last = date.fromisoformat(start), date.fromisoformat(end)
    while d <= last:
        yield d
        d += timedelta(days=1)


def fetch_day(day, routes, out_dir, retries=3):
    out = out_dir / f"{day.isoformat()}.csv.gz"
    if out.exists():
        return "skip", 0
    url = f"{BASE}/{day.isoformat()}.csv"
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=user_agent())
            with urllib.request.urlopen(req, timeout=120) as resp:
                text = io.TextIOWrapper(resp, encoding="utf-8", newline="")
                reader = csv.reader(text)
                header = next(reader)
                rt_col = header.index("rt")
                tmp = out.with_suffix(".tmp")
                kept = 0
                with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(header)
                    for row in reader:
                        if routes is None or (len(row) > rt_col and row[rt_col] in routes):
                            w.writerow(row)
                            kept += 1
                tmp.replace(out)  # only a complete day ever gets the final name
                return "ok", kept
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return f"missing ({e.code})", 0
            err = f"HTTP {e.code}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(5 * attempt)
    return f"failed: {err}", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", nargs="?")
    ap.add_argument("end", nargs="?")
    ap.add_argument("--routes", default=CFG["project"]["route"])
    ap.add_argument("--out", default=str(path("archive")))
    a = ap.parse_args()

    routes = None if a.routes.strip().lower() == "all" else {r.strip() for r in a.routes.split(",") if r.strip()}
    ranges = [(a.start, a.end)] if a.start and a.end else DEFAULT_RANGES
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_days = [d for s, e in ranges for d in days(s, e)]
    label = "all" if routes is None else ",".join(sorted(routes))
    print(f"{len(all_days)} days, routes={label}, out={out_dir}/")
    problems = []
    for i, d in enumerate(all_days, 1):
        status, kept = fetch_day(d, routes, out_dir)
        print(f"[{i}/{len(all_days)}] {d}  {status}  {kept} rows", flush=True)
        if status not in ("ok", "skip"):
            problems.append((d, status))

    if problems:
        print(f"\n{len(problems)} days not downloaded (rerun to retry):")
        for d, s in problems:
            print(f"  {d}  {s}")


if __name__ == "__main__":
    main()
