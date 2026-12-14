"""
List stops for a route so you can pick the <=10 stpid values for CTA_STOPS.

Usage:  python list_stops.py 79
Prints each direction's stops in pattern order with stpid (CTA's stop ID), name, lat/lon.
Put the chosen IDs in [logger] stops in config.toml.

Pick stops spread along the route, not clustered: you want crossings early,
middle, and late in the pattern so a forecast has somewhere to aim.
"""

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import CFG, api_key, user_agent  # noqa: E402

API_BASE = CFG["urls"]["cta_api"]


def call(endpoint, **params):
    query = urllib.parse.urlencode({**params, "key": api_key("cta"), "format": "json"})
    req = urllib.request.Request(f"{API_BASE}/{endpoint}?{query}", headers=user_agent())
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())["bustime-response"]


def main():
    api_key("cta")
    if len(sys.argv) != 2:
        sys.exit("usage: python list_stops.py <route>")
    route = sys.argv[1]

    dirs = call("getdirections", rt=route).get("directions", [])
    for d in dirs:
        name = d.get("dir") or d.get("id")
        print(f"\n=== route {route} / {name} ===")
        stops = call("getstops", rt=route, dir=name).get("stops", [])
        for s in stops:
            print(f"{s['stpid']:>6}  {s['stpnm'][:46]:<46} {s['lat']:.5f},{s['lon']:.5f}")
        print(f"({len(stops)} stops)")


if __name__ == "__main__":
    main()
