"""
Rebuild daily archive files from Mansueto's raw 5-minute snapshots, for days
whose combined daily CSV was never published.

As of 2026-11-02 the scraper is still running (raw snapshots exist) but the
step that combines them into full_day_data/<date>.csv stalled after Oct 27.

Each raw file is named by the exact second it was taken
(daily-scrape/<date>/HH:MM:SS.json), so for every 5-minute slot we probe the
likely seconds (most land 6-10 s after the mark) until one answers. Up to 8
probes run at once (ThreadPoolExecutor, from Python's concurrent.futures).
Not checked: whether the folder date and HH:MM:SS are UTC or Chicago time. The
parser goes by each row's own tmstmp, so this only matters at a range's edges.

    python rebuild_archive_days.py 2026-10-28 2026-10-30

Writes archive/<date>.csv.gz in the same layout as download_archive.py (all
routes) and archive/<date>.rebuilt.txt recording provenance and coverage.
"""

import csv
import gzip
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import CFG, path, user_agent  # noqa: E402

BASE = f"{CFG['urls']['mansueto']}/cta-stop-watch/daily-scrape"
OUT = path("archive")
COLS = ["vid", "tmstmp", "lat", "lon", "hdg", "pid", "rt", "des", "pdist", "dly", "tatripid",
        "origtatripno", "tablockid", "zone", "scrape_file"]
# Probe order: the common seconds first, then the rest of the minute, then the next minute.
SECONDS = [6, 7, 8, 9, 5, 10, 11, 12, 4, 13, 14, 15] + [s for s in range(60) if s not in
                                                        (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)]


def fetch(url):
    req = urllib.request.Request(url, headers=user_agent())
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return None
        raise


def slot(day, hh, mm):
    for minute in (mm, mm + 1):
        for s in SECONDS:
            name = f"{hh:02d}:{minute:02d}:{s:02d}.json"
            body = fetch(f"{BASE}/{day}/{urllib.parse.quote(name)}")
            if body:
                return name, body
    return None, None


def rebuild(day):
    slots = [(h, m) for h in range(24) for m in range(0, 60, 5)]
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda hm: slot(day, *hm), slots))
    rows, found = [], 0
    for name, body in results:
        if not body:
            continue
        found += 1
        key = f"cta-stop-watch/daily-scrape/{day}/{name}"
        for chunk in json.loads(body).values():
            for v in chunk.get("bustime-response", {}).get("vehicle", []):
                rows.append([v.get(c, "") for c in COLS[:-1]] + [key])
    out = OUT / f"{day}.csv.gz"
    with gzip.open(out, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    (OUT / f"{day}.rebuilt.txt").write_text(
        f"Rebuilt from {BASE}/{day}/ raw snapshots on {date.today()}.\n"
        f"{found} of {len(slots)} five-minute snapshots found; {len(rows)} vehicle rows.\n")
    print(f"{day}: {found}/{len(slots)} snapshots, {len(rows):,} rows -> {out.name}", flush=True)


if __name__ == "__main__":
    a, b = date.fromisoformat(sys.argv[1]), date.fromisoformat(sys.argv[2])
    d = a
    while d <= b:
        rebuild(d.isoformat())
        d += timedelta(days=1)
