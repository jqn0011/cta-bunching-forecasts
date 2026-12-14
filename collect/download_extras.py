"""
Download the two supporting datasets that download_archive.py doesn't fetch. Both are public, no key.
Safe to rerun: files already downloaded are skipped.

    python download_extras.py            # both
    python download_extras.py gtfs       # one section: gtfs or pids

    gtfs  CTA's current GTFS timetable (General Transit Feed Specification: the standard zip
          of routes, stops, trips and scheduled times) -> data/gtfs/cta_gtfs_<today>.zip.
          parse_arrivals.py reads the file pinned in [paths] gtfs_current, so point that at
          a new download when you want it used.
    pids  Mansueto's own stop-arrival times for every route pattern in the archive
          -> data/mansueto/processed_by_pid/trips_<pid>_full.parquet. Used only to check our
          arrival times against an independent pipeline (98% of arrivals matched, median
          difference 3-5 s). Run download_archive.py first: the pattern list is read from it.

A pattern (pid) is one exact path a route drives: a direction plus a variant such as a full
run or a short turn. CTA issues new pids when it reroutes, so the list is never hard-coded.
"""

import csv
import gzip
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import CFG, path, user_agent  # noqa: E402

DATA = path("data")
ARCHIVE = path("archive")
ROUTE = CFG["project"]["route"]
MANSUETO = f"{CFG['urls']['mansueto']}/cta-stop-watch"


def get(url, dest, timeout=300):
    """Download url to dest unless it already exists. Returns a status string."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers=user_agent())
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
            return f"ok {dest.stat().st_size / 1e6:.1f} MB"
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return f"missing ({e.code})"
            err = f"HTTP {e.code}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(5 * attempt)
    return f"failed: {err}"


def archive_pids(route=ROUTE):
    """Every pattern ID the route used in the downloaded archive days."""
    pids = set()
    for f in sorted(ARCHIVE.glob("*.csv.gz")):
        with gzip.open(f, "rt", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row["rt"] == route and row["pid"]:
                    pids.add(row["pid"].removesuffix(".0"))  # the archive mixes 1612 and 1612.0
    return sorted(pids, key=int)


def pids():
    found = archive_pids()
    if not found:
        print("pids: no archive days found; run download_archive.py first", flush=True)
        return
    print(f"pids: route {ROUTE} used {len(found)} patterns in the archive", flush=True)
    for pid in found:
        print("pid", pid, get(f"{MANSUETO}/processed_by_pid/trips_{pid}_full.parquet",
                              DATA / "mansueto/processed_by_pid" / f"trips_{pid}_full.parquet",
                              timeout=1800), flush=True)


def gtfs():
    today = date.today().isoformat()
    print("gtfs", get(CFG["urls"]["cta_gtfs"], DATA / "gtfs" / f"cta_gtfs_{today}.zip"), flush=True)


SECTIONS = dict(gtfs=gtfs, pids=pids)

if __name__ == "__main__":
    for name in sys.argv[1:] or SECTIONS:
        try:
            SECTIONS[name]()
        except Exception as e:
            print(name, "FAILED:", type(e).__name__, e, flush=True)
