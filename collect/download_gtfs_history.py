"""
Download the historical CTA GTFS timetable versions that were in effect during
each calendar range ([dates] calendar_ranges in config.toml), from Transitland's archive.
GTFS (General Transit Feed Specification) is the standard zip of routes, stops, trips
and scheduled times; CTA publishes a new version every few weeks.

Needs a free Transitland API key (transit.land -> sign up), in the environment
variable named by [keys] transitland:
    $env:TRANSITLAND_API_KEY = "your_key"; python download_gtfs_history.py

Writes ../data/gtfs/history/<sha1>.zip plus versions.csv listing each
version's service-date coverage, so every archive day can be matched to the
schedule that was actually running that day.
"""

import csv
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import CFG, api_key, path, user_agent  # noqa: E402

FEED = CFG["urls"]["transitland_feed"]
API = CFG["urls"]["transitland_api"]
OUT = path("data") / "gtfs/history"
RANGES = [tuple(r) for r in CFG["dates"]["calendar_ranges"]]
KEY = ""   # read in main()


def headers():
    return {"apikey": KEY, **user_agent()}


def call(path, **params):
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers=headers())
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def all_versions():
    versions, after = [], None
    while True:
        params = {"limit": 100}
        if after:
            params["after"] = after
        page = call(f"feeds/{FEED}/feed_versions", **params)
        versions += page.get("feed_versions", [])
        after = page.get("meta", {}).get("after")
        if not after or not page.get("feed_versions"):
            return versions


def overlaps(v, a, b):
    # Calendar dates are plain local dates (YYYY-MM-DD), so string comparison is date order.
    lo, hi = v.get("earliest_calendar_date"), v.get("latest_calendar_date")
    return lo and hi and lo <= b and hi >= a


def main():
    global KEY
    KEY = api_key("transitland")
    OUT.mkdir(parents=True, exist_ok=True)
    versions = all_versions()
    print(f"{len(versions)} CTA feed versions in Transitland")
    wanted = [v for v in versions if any(overlaps(v, a, b) for a, b in RANGES)]
    wanted.sort(key=lambda v: v["fetched_at"])
    print(f"{len(wanted)} overlap the archive ranges")

    with open(OUT / "versions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sha1", "fetched_at", "earliest_calendar_date", "latest_calendar_date", "file"])
        for v in wanted:
            dest = OUT / f"{v['sha1']}.zip"
            status = "skip"
            if not dest.exists():
                req = urllib.request.Request(f"{API}/feed_versions/{v['sha1']}/download",
                                             headers=headers())
                try:
                    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as out:
                        while chunk := r.read(1 << 20):
                            out.write(chunk)
                    status = f"ok {dest.stat().st_size / 1e6:.1f} MB"
                except urllib.error.HTTPError as e:
                    status = f"HTTP {e.code}"  # 401/403: plan or license limits this version
                    dest.unlink(missing_ok=True)
            print(v["fetched_at"][:10], v["earliest_calendar_date"], "->",
                  v["latest_calendar_date"], status, flush=True)
            w.writerow([v["sha1"], v["fetched_at"], v["earliest_calendar_date"],
                        v["latest_calendar_date"], dest.name if dest.exists() else ""])


if __name__ == "__main__":
    main()
