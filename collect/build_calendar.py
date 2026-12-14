"""
Day-level calendar flags for every date in [dates] calendar_ranges (config.toml).

    python build_calendar.py

Writes data/calendar/calendar.csv with one row per date:
    date, dow, weekend, cps_student_day, cps_reason, federal_holiday,
    cta_sunday_service, dst_change

Where each flag comes from:
    cps_student_day     Chicago Public Schools days without students are data, not a rule:
                        collect/cps_no_school.csv, copied from CPS's official calendars.
                        Add the new school year's rows before extending the dates.
    federal_holiday     computed from the federal rules (e.g. Thanksgiving = 4th Thursday of
                        November), on the holiday's own date, not the weekday it is observed on.
    cta_sunday_service  Sundays, plus the holidays named in [calendar] cta_sunday_service_holidays.
    dst_change          1 on a day the Chicago clock changes (daylight saving starts or ends),
                        read from the time zone database, so future rule changes are picked up
                        by updating the tzdata package.

Note: in the Fall 2026 results no forecast model read these flags; day type came from the day
of the week alone, so Thanksgiving counted as a weekday.
"""

import csv
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import CFG, ROOT, path  # noqa: E402

OUT = path("data") / "calendar/calendar.csv"
RANGES = [tuple(r) for r in CFG["dates"]["calendar_ranges"]]
TZ = ZoneInfo(CFG["project"]["timezone"])


def nth_weekday(year, month, weekday, n):
    """n-th given weekday (Mon=0) of a month; n=-1 for the last."""
    if n > 0:
        d = date(year, month, 1)
        d += timedelta((weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    d = date(year + month // 12, month % 12 + 1, 1) - timedelta(1)
    return d - timedelta((d.weekday() - weekday) % 7)


def federal_holidays(year):
    """US federal holidays on their actual dates. Labels for the fall ones match the 2026 results."""
    return {
        date(year, 1, 1): "New Year's Day",
        nth_weekday(year, 1, 0, 3): "Martin Luther King Jr. Day",
        nth_weekday(year, 2, 0, 3): "Washington's Birthday",
        nth_weekday(year, 5, 0, -1): "Memorial Day",
        date(year, 6, 19): "Juneteenth",
        date(year, 7, 4): "Independence Day",
        nth_weekday(year, 9, 0, 1): "Labor Day",
        nth_weekday(year, 10, 0, 2): "Columbus Day",
        date(year, 11, 11): "Veterans Day",
        nth_weekday(year, 11, 3, 4): "Thanksgiving",
        date(year, 12, 25): "Christmas",
    }


def clock_changes(d):
    """True if the local UTC offset differs between the start and end of the day."""
    a = datetime(d.year, d.month, d.day, tzinfo=TZ)
    b = a + timedelta(days=1)
    return a.utcoffset() != b.replace(tzinfo=TZ).utcoffset()


def cps_days():
    """(start, end, reason) rows; one-day entries win over long breaks if they overlap."""
    with open(ROOT / CFG["calendar"]["cps_no_school_file"], newline="", encoding="utf-8") as f:
        rows = [(date.fromisoformat(r["start"]), date.fromisoformat(r["end"]), r["reason"])
                for r in csv.DictReader(f)]
    return sorted(rows, key=lambda r: r[1] - r[0])


def main(out=OUT):
    cps = cps_days()
    sunday_holidays = set(CFG["calendar"]["cta_sunday_service_holidays"])
    rows = []
    for a, b in RANGES:
        d, last = date.fromisoformat(a), date.fromisoformat(b)
        while d <= last:
            fed = federal_holidays(d.year).get(d, "")
            weekend = d.weekday() >= 5
            reason = "Weekend" if weekend else next((r for s, e, r in cps if s <= d <= e), "")
            rows.append(dict(
                date=d.isoformat(), dow=d.strftime("%a"), weekend=int(weekend),
                cps_student_day=int(not reason), cps_reason=reason,
                federal_holiday=fed,
                cta_sunday_service=int(d.weekday() == 6 or fed in sunday_holidays),
                dst_change=int(clock_changes(d))))
            d += timedelta(days=1)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    weekday_off = [r for r in rows if not r["weekend"] and not r["cps_student_day"]]
    print(f"{len(rows)} days -> {out}")
    print(f"weekday no-school days: {len(weekday_off)}")
    for r in weekday_off:
        print(f"  {r['date']} {r['dow']}  {r['cps_reason']}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
