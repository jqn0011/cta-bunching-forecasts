"""
CTA Bus Tracker raw-response logger.

Design rule: store the raw API response verbatim and derive everything later.
The first guess at what to parse is always wrong, and re-collecting time is
impossible.

Stdlib only -- no pip install, nothing to break during a multi-week run.

Settings come from [logger] in config.toml; these environment variables override them:
    CTA_API_KEY    required, 25-char Bus Tracker key (never stored in a file)
    CTA_ROUTES     comma list of routes, max 10
    CTA_STOPS      comma list of stop IDs (stpid), max 10; empty turns off getpredictions
    CTA_DB         sqlite path
    CTA_INTERVAL   seconds between polls
    CTA_CONTEXT_EVERY  cycles between detour/alert polls

Run one logger at a time against a database and a key: two copies double the requests.

Request budget: one getvehicles call + one getpredictions call per cycle.
At 30s that is 5,760 requests/day, under the pessimistic 10,000/day key cap.
Every CTA_CONTEXT_EVERY cycles it also logs getdetours (+144/day against the
key) and the CTA customer alerts feed (separate public API, no key). Neither is
archived anywhere, and both explain otherwise-mysterious delays.
"""

import gzip
import json
import os
import signal
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import CFG, api_key, path, user_agent  # noqa: E402

API_BASE = CFG["urls"]["cta_api"]
ALERTS_URL = CFG["urls"]["cta_alerts"]
HTTP_TIMEOUT = 20
LOG = CFG["logger"]


def _list(var, default):
    raw = os.environ.get(var)
    return default if raw is None else [x.strip() for x in raw.split(",") if x.strip()]


API_KEY = api_key("cta", required=False)   # checked in main(), so importing this file needs no key
ROUTES = _list("CTA_ROUTES", LOG["routes"])
STOPS = _list("CTA_STOPS", LOG.get("stops", CFG["project"]["target_stops"]))
DB_PATH = os.environ.get("CTA_DB", str(path("logger_db")))
INTERVAL = int(os.environ.get("CTA_INTERVAL", LOG["interval_s"]))
CONTEXT_EVERY = int(os.environ.get("CTA_CONTEXT_EVERY", LOG["context_every"]))

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_poll (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    endpoint        TEXT    NOT NULL,
    requested_at    TEXT    NOT NULL,  -- ISO8601 UTC, when the request was sent (the bodies' own
                                       --   tmstmp/prdtm fields are Chicago local time)
    received_at     TEXT,              -- ISO8601 UTC, when the response landed
    params          TEXT    NOT NULL,  -- JSON, API key redacted
    http_status     INTEGER,
    ok              INTEGER NOT NULL,  -- 1 = body stored, 0 = failure
    failure         TEXT,              -- exception/timeout text when ok = 0
    body_gz         BLOB               -- gzipped raw response bytes
);
CREATE INDEX IF NOT EXISTS ix_raw_poll_time ON raw_poll (requested_at);
CREATE INDEX IF NOT EXISTS ix_raw_poll_ep   ON raw_poll (endpoint, requested_at);
"""

_stop = False


def _handle_signal(signum, frame):
    global _stop
    _stop = True
    sys.stderr.write(f"\n[{_now()}] signal {signum} received, finishing cycle then exiting\n")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path):
    conn = sqlite3.connect(path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def fetch(endpoint, params):
    """Return (http_status, body_bytes, failure_text, received_at)."""
    if endpoint == "alerts":
        # CTA customer alerts: separate public API, no key.
        url = f"{ALERTS_URL}?{urllib.parse.urlencode({**params, 'outputType': 'JSON'})}"
    else:
        query = urllib.parse.urlencode({**params, "key": API_KEY, "format": "json"})
        url = f"{API_BASE}/{endpoint}?{query}"
    req = urllib.request.Request(url, headers=user_agent())
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
            return resp.status, resp.read(), None, _now()
    except urllib.error.HTTPError as e:
        # Keep the error body: CTA returns its error codes in a normal response.
        try:
            body = e.read()
        except Exception:
            body = None
        return e.code, body, f"HTTPError {e.code}", _now()
    except Exception as e:
        return None, None, f"{type(e).__name__}: {e}", _now()


def record(conn, endpoint, params, requested_at, result):
    status, body, failure, received_at = result
    conn.execute(
        "INSERT INTO raw_poll (endpoint, requested_at, received_at, params,"
        " http_status, ok, failure, body_gz) VALUES (?,?,?,?,?,?,?,?)",
        (
            endpoint,
            requested_at,
            received_at,
            json.dumps(params, sort_keys=True),  # key deliberately not included
            status,
            1 if body else 0,
            failure,
            gzip.compress(body) if body else None,
        ),
    )
    conn.commit()
    return failure


def cycle(conn, with_context):
    calls = []
    # tmres=s gives YYYYMMDD HH:MM:SS instead of minute resolution.
    # getvehicles: every bus on the routes (vid, position, pattern pid, pdist = feet along it).
    # getpredictions: CTA's predicted arrival times (prdtm) at the stops; nothing else archives these.
    calls.append(("getvehicles", {"rt": ",".join(ROUTES), "tmres": "s"}))
    if STOPS:
        calls.append(("getpredictions", {"stpid": ",".join(STOPS), "tmres": "s"}))
    if with_context:
        calls.append(("getdetours", {}))  # all routes: detours elsewhere feed transfers
        calls.append(("alerts", {}))      # all routes, all modes (incl. Red Line)

    failures = []
    for endpoint, params in calls:
        requested_at = _now()
        failure = record(conn, endpoint, params, requested_at, fetch(endpoint, params))
        if failure:
            failures.append(f"{endpoint}: {failure}")
    return len(calls), failures


def main():
    if not API_KEY:
        api_key("cta")  # exits with a message naming the variable
    if len(ROUTES) > 10:
        sys.exit(f"getvehicles accepts at most 10 routes; got {len(ROUTES)}.")
    if len(STOPS) > 10:
        sys.exit(f"getpredictions accepts at most 10 stop IDs; got {len(STOPS)}.")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    conn = connect(DB_PATH)
    calls_per_cycle = 2 if STOPS else 1
    budget = int(86400 / INTERVAL) * calls_per_cycle + int(86400 / INTERVAL / CONTEXT_EVERY)

    sys.stderr.write(
        f"[{_now()}] logging routes={','.join(ROUTES)} "
        f"stops={','.join(STOPS) or 'none'} interval={INTERVAL}s db={DB_PATH}\n"
        f"[{_now()}] projected {budget} requests/day\n"
    )

    polls = 0
    fail_count = 0
    while not _stop:
        started = time.time()
        n, failures = cycle(conn, with_context=(polls % CONTEXT_EVERY == 0))
        polls += 1
        fail_count += len(failures)
        for f in failures:
            sys.stderr.write(f"[{_now()}] FAIL {f}\n")
        if polls % 120 == 0:  # hourly at 30s
            sys.stderr.write(f"[{_now()}] {polls} cycles, {fail_count} failed calls\n")
        # Sleep to the next interval boundary; a slow response shortens the wait
        # rather than drifting the schedule.
        remaining = INTERVAL - (time.time() - started)
        while remaining > 0 and not _stop:
            time.sleep(min(1.0, remaining))
            remaining = INTERVAL - (time.time() - started)

    conn.close()
    sys.stderr.write(f"[{_now()}] stopped after {polls} cycles, {fail_count} failed calls\n")


if __name__ == "__main__":
    main()
