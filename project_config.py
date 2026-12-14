"""
Load config.toml (the project's settings) for any script in the repo.

    from project_config import CFG, path, api_key, user_agent

Scripts in subfolders put the repo root on sys.path first:

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

Standard library only (tomllib needs Python 3.11 or newer).
"""

import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent

with open(ROOT / "config.toml", "rb") as f:
    CFG = tomllib.load(f)


def path(name):
    """A [paths] entry as an absolute path."""
    return ROOT / CFG["paths"][name]


def api_key(name, required=True):
    """Read a key from the environment variable that [keys] names. Keys are never stored in files."""
    var = CFG["keys"][name]
    key = os.environ.get(var, "").strip()
    if required and not key:
        sys.exit(f"{var} is not set. Set it in your shell first (see collect/README.md).")
    return key


def user_agent():
    return {"User-Agent": CFG["project"]["user_agent"]}


def leads():
    """[forecast] leads as {lead minutes: (low, high) expected-travel-time window}."""
    return {int(k): tuple(v) for k, v in CFG["forecast"]["leads"].items()}
