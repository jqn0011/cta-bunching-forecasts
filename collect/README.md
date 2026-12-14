# collect: getting the data

Scripts that download or record CTA bus data and turn bus positions into stop arrival
times. Everything they write goes under `data/` (and `collect/archive/`, `collect/cta_raw.sqlite`),
none of which is in git.

All settings live in `config.toml` at the repo root. API keys never go in a file: set them in
your shell, and the config only names the environment variables.

```powershell
$env:CTA_API_KEY = "your_key"          # CTA Bus Tracker, free from CTA's developer site
$env:TRANSITLAND_API_KEY = "your_key"  # only for download_gtfs_history.py
```

```bash
export CTA_API_KEY=your_key
```

## Order to run them

| Step | Script | What it does | Needs |
|---|---|---|---|
| 1 | `download_archive.py` | Bus positions every 5 min from the Mansueto Institute's StopWatch archive, for `[dates] archive_ranges` | nothing |
| 1b | `rebuild_archive_days.py` | Rebuilds a day from raw 5-minute snapshots when the archive's daily file was never published | nothing |
| 2 | `download_extras.py` | CTA's current GTFS timetable; Mansueto's own arrival times (to cross-check ours) | step 1 |
| 3 | `download_gtfs_history.py` | Past timetable versions, so each day is matched to the schedule that ran | Transitland key |
| 4 | `build_calendar.py` | One row per date: school day, holiday, Sunday service, clock change | nothing |
| 5 | `list_stops.py` | Lists a route's stop IDs so you can choose `[logger] stops` | CTA key |
| 6 | `cta_logger.py` | Records CTA's live feed every 30 s: bus positions, CTA's arrival predictions, detours, alerts | CTA key |
| 7 | `check_health.py` | Sanity checks on the logger's database; run it after the first day | step 6 |
| 8 | `parse_arrivals.py` | Bus positions -> the time each bus reached each stop | steps 1-2 (and 6 for `logger`) |
| 9 | `freeze_manifest.py` | SHA-256 fingerprint of every raw input, so a frozen dataset can be verified | any time |

The CTA predictions (step 6) are the one input nobody else archives. Start the logger early:
days it missed can never be recovered.

## Terms

CTA Bus Tracker field names, as they appear in the data:

| Term | Meaning |
|---|---|
| `vid` | Vehicle ID: one bus. |
| `rt` | Route, e.g. `79`. |
| `pid` | Pattern ID: one exact path a route drives, i.e. a direction plus a variant such as a full run or a short turn. CTA issues new pids when it reroutes, so scripts read them from the data instead of listing them. |
| `pdist` | Feet the bus has travelled along its pattern. |
| `tmstmp` | When CTA took the position. **Chicago local time with no zone attached.** The archive cuts it to the minute; the logger asks for seconds (`tmres=s`). |
| `tatripid`, `origtatripno` | CTA's trip identifiers. With `vid` and `pid` they separate one trip from the next. |
| `des` | The destination sign. |
| `stpid` | Stop ID. |
| `prdtm` | A predicted arrival time from `getpredictions`, also Chicago local time. |
| `dyn` | Prediction status; `1` marks a canceled trip (no vehicle). |
| `typ` | Prediction type; `A` = arrival. |
| `psgld` | Passenger load, when CTA reports it. `check_health.py` shows whether it carries real values. |

Definitions the project uses (and the paper states):

| Term | Meaning |
|---|---|
| ping | One reported position of one bus at one moment. |
| arrival | When a bus reached a stop's position along its pattern, interpolated between the two pings either side of it. `bracket_s` is the gap between those pings: smaller means a more trustworthy time. |
| headway | Time between two consecutive arrivals at the same stop in the same direction. |
| bunched | Arriving **less than 2 minutes** behind the previous bus at the same stop in the same direction. This is the project's choice; CTA's own performance metric counts 60 seconds or less. |
| service day | 3 am to 3 am Chicago time (`[project] service_day_start_hour`), so a 1 am trip counts with the evening before. |
| lead | How many minutes before the arrival a forecast is issued. |

## Time zones

- Stored times are UTC. The logger's `requested_at` and `received_at` are UTC; `parse_arrivals.py`
  converts `tmstmp` from Chicago time to UTC (`t_utc`, `arr_utc`) in one place, naming the zone.
- Local time is used only where people use it: the service day and the day of the week.
- On the night clocks fall back, 1:00-2:00 am happens twice, so a `tmstmp` in that hour could be
  either instant. The parser drops those pings (about an hour of sparse late-night service).
  `requested_at` could place them, but this isn't done.
- Archive stamps are cut to the minute (14:05 means 14:05:00-14:05:59). The parser reads each as
  the minute's midpoint, which removed a 31-second bias measured against the 30-second logger.
- Not checked: whether the archive's daily files and raw snapshot names follow UTC days or
  Chicago days. The parser goes by each row's own `tmstmp`, so this matters only at a range's edges.

## Logger notes

```bash
python collect/cta_logger.py
```

- Two calls per 30-second cycle, 5,760 requests a day, plus detours and alerts every 10 minutes.
  This stays under a cautious 10,000-a-day key limit. CTA's v3 guide documents 100,000; which
  limit applies to a given key wasn't verified.
- Run one logger per key and database. Two copies double the requests and store every
  prediction twice. (In Fall 2026 two copies ran by mistake for six weeks; the analysis drops
  the duplicates.)
- It stops cleanly on Ctrl+C or SIGTERM after finishing the current cycle.
- To keep it running across reboots on Windows, use Task Scheduler with an "At startup"
  trigger (not tested).
- CTA returns its error codes inside normal HTTP 200 responses, so a 200 doesn't mean success.
  `check_health.py` reads them out; a used-up daily quota shows up there.

## What breaks first

If you come back to this later, check these before anything else:

1. **URLs** in `[urls]`: the Mansueto archive host, CTA's API version (v3), and the alerts URL.
2. **The school calendar**: add the new school year's rows to `collect/cps_no_school.csv`.
3. **CTA's Sunday-service holidays**: `[calendar] cta_sunday_service_holidays` lists the ones
   seen in the 2026 dates; check CTA's current holiday schedule.
4. **The pinned timetable**: `[paths] gtfs_current`. Point it at a new download from
   `download_extras.py gtfs` when the route or stops change.
5. **Time zone rules**: daylight saving dates come from the `tzdata` package; keep it updated.

## Attribution

- Bus position archive: Mansueto Institute for Urban Innovation, StopWatch, building on Chi
  Hack Night's Ghost Buses project.
- Live data: CTA Bus Tracker API, used under CTA's Developer Terms of Use. Data provided by
  Chicago Transit Authority.
- Historical timetables: Transitland, under the Transitland terms.
- School calendar: Chicago Public Schools official calendars (sources listed per row in
  `cps_no_school.csv`).
