"""
Fingerprint every raw input (SHA-256 of each file), so a frozen dataset can be verified later.
Writes the file named by [paths] manifest in config.toml. The manifest is small and belongs in
git; the data itself does not.

    python freeze_manifest.py

Run it when you freeze the training data, and again after the live period, so anyone with the
same files can confirm they match.
"""
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import ROOT, path  # noqa: E402

DATA = path("data")
GROUPS = {
    "archive (Mansueto StopWatch; *.rebuilt.txt marks days rebuilt from raw snapshots)":
        sorted(path("archive").glob("*")),
    "gtfs (Transitland history + current CTA)":
        sorted((DATA / "gtfs").rglob("*.zip")) + sorted((DATA / "gtfs").rglob("versions.csv")),
    "calendar (built from collect/cps_no_school.csv and the holiday rules)":
        sorted((DATA / "calendar").glob("*")),
    "weather (IEM ASOS, Midway)": [DATA / "derived/weather_mdw.parquet"],
    "logger database (irreplaceable: CTA's predictions are archived nowhere else)": [path("logger_db")],
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


rows = []
for group, files in GROUPS.items():
    for p in files:
        if p.is_file():
            rows.append(dict(group=group, path=p.relative_to(ROOT).as_posix(),
                             bytes=p.stat().st_size, sha256=sha256(p)))
out = path("manifest")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["group", "path", "bytes", "sha256"])
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} files, {sum(r['bytes'] for r in rows) / 1e9:.2f} GB -> {out}")
