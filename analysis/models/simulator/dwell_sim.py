"""
Dwell feedback, step 2: a minimal bus-dwell ensemble, scored like the analogs.

    python -m analysis.models.simulator.dwell_sim fit       # run-time model, archive training split only
    python -m analysis.models.simulator.dwell_sim states    # issue-time states for tune, test and live cases
    python -m analysis.models.simulator.dwell_sim tune      # choose settings on the tune split (Oct 1-23)
    python -m analysis.models.simulator.dwell_sim score     # test week + live period, once (declared second run)

The model (step 1 is dwell_slopes.py). Each bus runs the corridor as a chain of
half-mile segments between timing stops. The run time of segment k, for a bus
that reaches its start stop with headway h (time since the previous bus of any
pattern passed that stop), is

    R = alpha[k, hour, daytype] + lam * beta[k] * clip(h, 2, 20) + sig * eps

  alpha   mean run time, training archive (2024, 2025, Sep 2026)
  beta    the within-cell slope from step 1, per segment; flat below 2 min
          because bunched followers do not speed up (figures/diagnostics/dwell_shape.png)
  eps     residuals drawn as whole historical trips (a random training trip of
          the same day type and time of day supplies its residuals on every
          segment), so a trip's own run-to-run correlation is kept
  lam     1 = passenger feedback on, 0 = off (the ablation)

Issue state, from the same 5-minute inputs the analogs saw: each bus's last
ping in the slot (pattern, distance along it) and, at every timing stop, the
latest passage already observable at the issue time (an interpolated arrival
counts once the ping after the stop exists). Buses at a terminal leave one
median headway after the bus ahead, or now if that has passed.

Simulation, per issue time and direction, 200 members: buses are run front to
back, so a bus's headway at each stop is measured against the buses ahead of
it (observed passages, or their simulated ones). The forecast for a case is
the share of members in which its bus reaches the target less than 2 min after
the previous bus of any kind, including buses that overtook it.

Settings chosen on the tune split only (archive inputs, archive truth): noise
kind (residuals vs climatology, or within the hour-day cell), noise scale,
feedback on/off, Gaussian dressing of the simulated headway, and shrinkage
toward the trailing 4-week climatology (as the analogs do). The test week
(archive inputs/truth, the cases in forecasts_test.parquet) and the live period
(thinned-logger inputs, 30-s truth, forecasts_logger.parquet) are then scored
once, as a declared post-freeze second run.

Writes results/dwell_model.npz, results/dwell_states_*.pkl, results/dwell_tune*.csv,
results/dwell_choice.json, results/dwell_scores_*.csv, results/forecasts/dwell_forecasts_{test,live}.parquet,
results/dwell_scoring_log.txt
"""

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import ndtr


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401
FC = path("forecasts")  # results/forecasts: the published forecasts
FC.mkdir(parents=True, exist_ok=True)


from analysis.models.simulator import dwell_slopes as S

D, RES, FIG = path("data") / "derived", path("results"), path("figures_diagnostics")
FIG.mkdir(parents=True, exist_ok=True)
TZ = CFG["project"]["timezone"]
DIRS = ["West", "East"]
TP_IDS = {d: [s for s, _ in S.TP[d]] for d in DIRS}
K1 = len(TP_IDS["West"])       # 21 timing stops per direction
K = K1 - 1                     # 20 segments
DT = {"wkd": 0, "sat": 1, "sun": 2}
H_LO, H_HI = 2.0, 20.0
M = 200
SEED = CFG["scoring"]["seed"]
BUNCH = CFG["event"]["bunch_min"]
P_MIN, P_MAX = CFG["scoring"]["p_min"], CFG["scoring"]["p_max"]
TERMINAL_FT = 500              # a bus this close to its pattern's start is at the terminal
MAX_WORLDS = 96                # worlds per simulation batch (memory)
LOOKBACK_SLOTS = 2             # other buses: latest ping within the last 10 min
KEY = ["issue_utc", "vid", "stpid", "lead"]
TARGET_K = {s: (d, k) for d in DIRS for k, s in enumerate(TP_IDS[d]) if S.TP[d][k][1].endswith("*")}


def tod_bin(hour):
    return np.searchsorted([6, 9, 15, 19], hour, side="right")


# ------------------------------------------------------------------ fit

def fit():
    t0 = time.time()
    s = pd.read_parquet(RES / "dwell_segments_archive.parquet")
    s = s[(s.split == "train") & s.run_ok].copy()
    s["dt"] = s.daytype.map(DT).astype("int8")
    s["x"] = s.h.clip(H_LO, H_HI)
    rng = np.random.default_rng(SEED)
    beta = np.zeros((2, K))
    alpha = np.zeros((2, K, 24, 3))
    rmin = np.zeros((2, K))
    hmed = np.zeros((2, K1, 24, 3))
    E, pools = {"full": [], "idio": []}, []
    for di, d in enumerate(DIRS):
        x = s[s.direction == d].copy()
        xx = x[x.h.notna() & (x.h <= S.H_MAX)]
        w = S.within(xx, ("seg", "hour", "service_date"), cols=("run_min", "x"))
        for k in range(K):
            g = w[w.seg == k]
            beta[di, k] = (g.x_w * g.run_min_w).sum() / (g.x_w ** 2).sum()
        # Unknown headway -> the cell's mean x (affects only alpha's level, not beta).
        x["xf"] = x.x.fillna(x.groupby(["seg", "hour", "dt"]).x.transform("mean")).fillna(x.x.mean())
        x["adj"] = x.run_min - beta[di, x.seg.to_numpy()] * x.xf
        cell = x.groupby(["seg", "hour", "dt"]).adj.agg(["sum", "count"])
        par = x.groupby(["seg", "dt"]).adj.mean()
        segm = x.groupby("seg").adj.mean()
        for k in range(K):
            for dt in range(3):
                p = par.get((k, dt), segm[k])
                for hr in range(24):
                    sm, n = cell.loc[(k, hr, dt)] if (k, hr, dt) in cell.index else (0.0, 0)
                    alpha[di, k, hr, dt] = (sm + 20 * p) / (n + 20)
            rmin[di, k] = x[x.seg == k].run_min.quantile(0.005)
        # Median headway at each timing stop (terminal dispatch spacing).
        hm = xx.groupby(["seg", "hour", "dt"]).h.median()
        hm_s = xx.groupby(["seg", "dt"]).h.median()
        for k in range(K1):
            kk = min(k, K - 1)
            for dt in range(3):
                for hr in range(24):
                    hmed[di, k, hr, dt] = hm.get((kk, hr, dt), hm_s.get((kk, dt), 10.0))
        # Residuals: vs climatology ('full'), and within the segment-hour-day cell ('idio').
        x["e_full"] = x.run_min - alpha[di, x.seg.to_numpy(), x.hour.to_numpy(), x.dt.to_numpy()] \
            - beta[di, x.seg.to_numpy()] * x.xf
        cellkey = ["seg", "hour", "service_date"]
        n = x.groupby(cellkey).run_min.transform("size")
        x["e_idio"] = np.where(n > 1, (x.run_min - x.groupby(cellkey).run_min.transform("mean"))
                               - beta[di, x.seg.to_numpy()] * (x.xf - x.groupby(cellkey).xf.transform("mean")),
                               np.nan)
        first = x.sort_values("entry_utc").groupby("trip").agg(hour=("hour", "first"), dt=("dt", "first"))
        first["tod"] = tod_bin(first.hour.to_numpy())
        for kind in ("full", "idio"):
            mat = x.pivot_table(index="trip", columns="seg", values=f"e_{kind}", aggfunc="first")
            mat = mat.reindex(index=first.index, columns=range(K))
            arr = mat.to_numpy(dtype="float32")
            # Fill gaps (short trips, unknown cells) with draws from the same segment,
            # day type and time of day.
            for (dt, tod), idx in first.groupby(["dt", "tod"]).indices.items():
                for k in range(K):
                    col = arr[idx, k]
                    ok = col[np.isfinite(col)]
                    if len(ok) == 0:
                        ok = arr[:, k][np.isfinite(arr[:, k])]
                    miss = ~np.isfinite(col)
                    col[miss] = rng.choice(ok, miss.sum())
                    arr[idx, k] = col
            E[kind].append(arr)
        pools.append({key: idx.astype("int32") for key, idx in first.groupby(["dt", "tod"]).indices.items()})
        print(f"[{d}] beta sum {beta[di].sum():.3f}; residual sd full {np.nanstd(x.e_full):.3f}, "
              f"idio {np.nanstd(x.e_idio):.3f}; {len(first):,} trips ({time.time() - t0:.0f}s)", flush=True)
    sp = pd.read_csv(D / "stop_pdist_79.csv", dtype={"pid": str, "stpid": str})
    seglen = np.zeros((2, K))
    for di, (d, pid) in enumerate(zip(DIRS, ["1599", "1612"])):
        p = sp[sp.pid == pid].set_index("stpid").stop_pdist
        seglen[di] = np.diff([p[s] for s in TP_IDS[d]])
    model = dict(beta=beta, alpha=alpha, rmin=rmin, hmed=hmed, seglen=seglen,
                 E_full_West=E["full"][0], E_full_East=E["full"][1],
                 E_idio_West=E["idio"][0], E_idio_East=E["idio"][1])
    np.savez(RES / "dwell_model.npz", **model)
    with open(RES / "dwell_pools.pkl", "wb") as fh:
        pickle.dump(pools, fh)
    pd.DataFrame({"direction": np.repeat(DIRS, K), "seg": np.tile(range(K), 2), "beta": beta.ravel(),
                  "name": [f"{S.TP[d][k][1]} -> {S.TP[d][k + 1][1]}" for d in DIRS for k in range(K)]}
                 ).to_csv(RES / "dwell_model_beta.csv", index=False)
    print(f"model saved ({time.time() - t0:.0f}s)")


def load_model():
    z = np.load(RES / "dwell_model.npz")
    m = {k: z[k] for k in ("beta", "alpha", "rmin", "hmed", "seglen")}
    m["E"] = {(kind, di): z[f"E_{kind}_{d}"] for kind in ("full", "idio") for di, d in enumerate(DIRS)}
    with open(RES / "dwell_pools.pkl", "rb") as fh:
        m["pools"] = pickle.load(fh)
    return m


# ------------------------------------------------------------------ states

def archive_pings(dates):
    parts = []
    for day in dates:
        f = path("archive") / f"{day}.csv.gz"
        if f.exists():
            d = pd.read_csv(f, dtype=str, usecols=["vid", "tmstmp", "lat", "lon", "pid", "rt", "pdist", "tatripid"])
            parts.append(d[d.rt == "79"])
    a = pd.concat(parts, ignore_index=True)
    a["pid"] = a.pid.str.replace(r"\.0$", "", regex=True)
    for c in ("lat", "lon", "pdist"):
        a[c] = pd.to_numeric(a[c], errors="coerce")
    a["t_local"] = pd.to_datetime(a.tmstmp, format="%Y%m%d %H:%M") + pd.Timedelta(seconds=30)
    a = a.dropna(subset=["lat", "lon", "pdist", "t_local"])
    a["t_utc"] = a.t_local.dt.tz_localize(TZ, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    a = a.dropna(subset=["t_utc"]).drop_duplicates(["vid", "t_utc", "pdist"])
    return a[["vid", "t_utc", "pid", "pdist"]].reset_index(drop=True)


def thinned_pings():
    a = pd.read_parquet(D / "pings_thinned_79.parquet", columns=["vid", "t_utc", "pid", "pdist", "lat", "lon"])
    a = a.dropna(subset=["lat", "lon", "pdist"])
    return a[["vid", "t_utc", "pid", "pdist"]].reset_index(drop=True)


def tp_arrivals(kind, pings, lo, hi):
    """Arrivals at timing stops with the time each became observable (the ping after the stop)."""
    src = {"archive": "headways_archive_79.parquet", "thinned": "headways_thinned_79.parquet"}[kind]
    stops = [s for d in DIRS for s in TP_IDS[d]]
    a = pq.read_table(D / src, columns=["vid", "direction", "stpid", "arr_utc", "headway_min", "headway_valid",
                                        "service_date"],
                      filters=[("stpid", "in", stops), ("service_date", ">=", pd.Timestamp(lo).date()),
                               ("service_date", "<=", pd.Timestamp(hi).date())]).to_pandas()
    a["k"] = -1
    for d in DIRS:
        idx = {s: k for k, s in enumerate(TP_IDS[d])}
        m = (a.direction == d) & a.stpid.isin(idx)
        a.loc[m, "k"] = a.loc[m, "stpid"].map(idx)
    a = a[a.k >= 0].copy()
    a["h"] = np.where(a.headway_valid, a.headway_min, np.nan)
    a = pd.merge_asof(a.sort_values("arr_utc"), pings[["vid", "t_utc"]].sort_values("t_utc")
                      .rename(columns={"t_utc": "known_utc"}), left_on="arr_utc", right_on="known_utc",
                      by="vid", direction="forward", tolerance=pd.Timedelta("13min"))
    a["known_utc"] = a.known_utc.fillna(a.arr_utc + pd.Timedelta("13min"))
    return a[["vid", "direction", "k", "arr_utc", "known_utc", "h"]]


def pattern_tps():
    sp = pd.read_csv(D / "stop_pdist_79.csv", dtype={"pid": str, "stpid": str})
    out = {}
    for pid, g in sp.groupby("pid"):
        d = g.direction.iat[0]
        if d not in DIRS:
            continue
        p = g.set_index("stpid").stop_pdist
        out[pid] = (d, np.array([p.get(s, np.nan) for s in TP_IDS[d]], dtype=float))
    return out


def states(kind, cases, name):
    """Issue-time state of every bus in each (issue time, direction) a case needs."""
    t0 = time.time()
    loc = cases.issue_utc.dt.tz_convert(TZ)
    lo = (loc.min() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    hi = (loc.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if kind == "archive":
        pings = archive_pings(pd.date_range(lo, hi).strftime("%Y-%m-%d"))
    else:
        pings = thinned_pings()
    arr = tp_arrivals(kind, pings, lo, hi)
    pt = pattern_tps()
    print(f"[{name}] {len(pings):,} pings, {len(arr):,} timing-stop arrivals ({time.time() - t0:.0f}s)",
          flush=True)

    snap = pings[pings.pid.isin(pt)].copy()
    snap["direction"] = snap.pid.map({p: v[0] for p, v in pt.items()})
    # Each bus's latest ping within the last LOOKBACK_SLOTS slots. The 5-min archive skips
    # a bus in about one slot in four (on Oct 1 the actual leader was in the issue slot for
    # 74% of cases, within the last two slots for 90%). The case's own bus always pinged in
    # the issue slot, so its state is the one the analogs saw.
    slot = snap.t_utc.dt.floor("5min") + pd.Timedelta("5min")
    snap = pd.concat([snap.assign(issue_utc=slot + pd.Timedelta(minutes=5 * i)) for i in range(LOOKBACK_SLOTS)])
    snap = snap.sort_values("t_utc").drop_duplicates(["vid", "issue_utc"], keep="last")
    worlds = cases.assign(direction=cases.stpid.map({s: v[0] for s, v in TARGET_K.items()}))[
        ["issue_utc", "direction"]].drop_duplicates()
    snap = snap.merge(worlds, on=["issue_utc", "direction"])

    # Position on the timing-stop chain of the bus's own pattern.
    k_cur = np.full(len(snap), -9, int)
    k_first = np.zeros(len(snap), int)
    k_last = np.zeros(len(snap), int)
    frac = np.zeros(len(snap))
    dist_first = np.zeros(len(snap))
    for pid, idx in snap.groupby("pid").indices.items():
        _, tpd = pt[pid]
        have = np.where(np.isfinite(tpd))[0]
        if len(have) < 2:
            continue
        pdv = snap.pdist.to_numpy()[idx]
        pos = np.searchsorted(tpd[have], pdv, side="right") - 1
        kc = np.where(pos >= 0, have[np.clip(pos, 0, None)], have[0] - 1)
        k_cur[idx] = kc
        k_first[idx] = have[0]
        k_last[idx] = have[-1]
        nxt = np.clip(kc + 1, have[0], have[-1])
        cur = np.clip(kc, have[0], have[-1])
        span = tpd[nxt] - tpd[cur]
        frac[idx] = np.where((pos >= 0) & (kc < have[-1]) & (span > 0), (pdv - tpd[cur]) / np.where(span > 0, span, 1), 0)
        dist_first[idx] = np.where(pos < 0, tpd[have[0]] - pdv, 0)
    snap["k_cur"], snap["k_first"], snap["k_last"] = k_cur, k_first, k_last
    snap["frac"] = np.clip(frac, 0, 1)
    snap["pre"] = snap.k_cur < snap.k_first
    snap["dist_first"] = dist_first
    snap["terminal"] = snap.pre & (snap.pdist < TERMINAL_FT)
    # Simulate only up to the last target stop of the direction.
    kneed = {d: max(k for s, (dd, k) in TARGET_K.items() if dd == d) for d in DIRS}
    snap["k_last"] = np.minimum(snap.k_last, snap.direction.map(kneed))
    snap = snap[(snap.k_cur > -9) & (snap.k_cur < snap.k_last)].copy()

    # The bus's own passage at the start of its current segment, and its headway there.
    own = arr.rename(columns={"k": "k_own", "arr_utc": "own_utc", "h": "h_own"})
    snap = pd.merge_asof(snap.sort_values("t_utc"), own[["vid", "direction", "k_own", "own_utc", "h_own"]]
                         .sort_values("own_utc"), left_on="t_utc", right_on="own_utc", by=["vid", "direction"],
                         direction="backward", tolerance=pd.Timedelta("40min"))
    snap["h_entry"] = np.where(snap.k_own == snap.k_cur, snap.h_own, np.nan)
    snap["progress"] = np.where(snap.pre, snap.k_first - 1 + 0.5 * (~snap.terminal), snap.k_cur + snap.frac)
    snap = snap.sort_values(["issue_utc", "direction", "progress"], ascending=[True, True, False])

    # Latest observable passage at each timing stop, per world.
    hist = {}
    for d in DIRS:
        wt = pd.DatetimeIndex(worlds[worlds.direction == d].issue_utc.unique()).sort_values()
        wt_naive = wt.tz_convert("UTC").tz_localize(None).to_numpy()
        H = np.full((len(wt), K1), np.datetime64("NaT"), dtype="datetime64[ns]")
        for k in range(K1):
            a = arr[(arr.direction == d) & (arr.k == k)].sort_values("known_utc")
            if a.empty:
                continue
            kn = a.known_utc.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
            cm = np.maximum.accumulate(a.arr_utc.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy())
            i = np.searchsorted(kn, wt_naive, side="right") - 1
            H[i >= 0, k] = cm[i[i >= 0]]
        hist[d] = (wt, H)
    out = dict(snap=snap[["issue_utc", "direction", "vid", "pid", "t_utc", "k_cur", "k_first", "k_last", "frac",
                          "pre", "terminal", "dist_first", "h_entry"]].reset_index(drop=True), hist=hist)
    with open(RES / f"dwell_states_{name}.pkl", "wb") as fh:
        pickle.dump(out, fh)
    n_w = len(worlds)
    print(f"[{name}] {n_w:,} worlds, {len(snap):,} bus states, mean {len(snap) / n_w:.1f} buses per world, "
          f"entry headway known {np.isfinite(snap.h_entry).mean():.1%}, at terminal {snap.terminal.mean():.1%} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return out


def load_cases(name):
    if name == "tune":
        c = pd.read_parquet(D / "analogs_tune.parquet")
        b = pd.read_parquet(D / "baselines_tune.parquet", columns=KEY + ["daytype"])
        c = c.merge(b, on=KEY, how="left")
    elif name == "test":
        c = pd.read_parquet(FC / "forecasts_test.parquet")
    elif name == "live":
        c = pd.read_parquet(FC / "forecasts_logger.parquet")
        c = c[(c.split == "live") & c.has_truth]
    return c.reset_index(drop=True)


def build_states():
    for name, kind in [("tune", "archive"), ("test", "archive"), ("live", "thinned")]:
        states(kind, load_cases(name), name)


# ------------------------------------------------------------------ simulation

def batches(st):
    """Group worlds by (local date, direction) and cut into chunks of MAX_WORLDS."""
    snap = st["snap"]
    for d in DIRS:
        wt, H = st["hist"][d]
        s = snap[snap.direction == d]
        loc = wt.tz_convert(TZ)
        day = loc.strftime("%Y-%m-%d")
        for dd in np.unique(day):
            wi_all = np.where(day == dd)[0]
            for c0 in range(0, len(wi_all), MAX_WORLDS):
                wi = wi_all[c0:c0 + MAX_WORLDS]
                yield d, dd, wt[wi], H[wi], s[s.issue_utc.isin(wt[wi])]


def pack(d, day, wt, H, s, model, rng):
    """Arrays for one batch. Times are minutes since local midnight of `day` (no DST change
    falls inside the tune, test or live periods)."""
    di = DIRS.index(d)
    ref = pd.Timestamp(day).tz_localize(TZ)
    W = len(wt)
    wpos = pd.Series(np.arange(W), index=wt)
    s = s.assign(w=wpos.reindex(s.issue_utc).to_numpy())
    s["b"] = s.groupby("w").cumcount()
    B = int(s.b.max()) + 1 if len(s) else 1

    def grid(col, fill, dtype):
        g = np.full((W, B), fill, dtype)
        g[s.w.to_numpy(), s.b.to_numpy()] = s[col].to_numpy()
        return g

    mins = lambda t: ((t - ref).dt.total_seconds() / 60).to_numpy()  # noqa: E731
    tw = ((wt - ref).total_seconds() / 60).to_numpy()
    hist = ((pd.DatetimeIndex(H.ravel()).tz_localize("UTC") - ref).total_seconds() / 60).to_numpy()
    hist = np.where(np.isfinite(hist), hist, -np.inf).reshape(W, K1).astype("float32")
    loc_hour = wt.tz_convert(TZ).hour.to_numpy()
    svc = (wt.tz_convert(TZ) - pd.Timedelta(hours=3))
    dt = np.select([svc.dayofweek == 6, svc.dayofweek == 5], [2, 1], 0)
    b = dict(d=d, di=di, W=W, B=B, wt=wt, tw=tw, hist=hist, dt=dt, hour=loc_hour,
             exists=grid("b", -1, int) >= 0)
    s = s.assign(tp=mins(s.t_utc))
    b["t_ping"] = grid("tp", np.nan, float)
    for col, fill, dtype in [("k_cur", 0, int), ("k_first", 0, int), ("k_last", 0, int), ("frac", 0.0, float),
                             ("pre", False, bool), ("terminal", False, bool), ("dist_first", 0.0, float),
                             ("h_entry", np.nan, float)]:
        b[col] = grid(col, fill, dtype)
    b["vid"] = grid("vid", "", object)
    # Travel to the first timing stop for buses before it, at the first segment's usual speed.
    kf = np.clip(b["k_first"], 0, K - 1)
    speed = model["seglen"][di][kf] / np.maximum(model["alpha"][di][kf, loc_hour[:, None], dt[:, None]], 0.1)
    b["travel_first"] = b["dist_first"] / speed
    b["hmed_first"] = model["hmed"][di][b["k_first"], loc_hour[:, None], dt[:, None]]
    b["hmed_cur"] = model["hmed"][di][np.clip(b["k_cur"], 0, K1 - 1), loc_hour[:, None], dt[:, None]]
    # Residual trips: one historical trip per (world, bus, member), same day type and time of day.
    pools = model["pools"][di]
    tod = tod_bin(loc_hour)
    rows = np.zeros((W, B, M), np.int32)
    for w in range(W):
        pool = pools.get((int(dt[w]), int(tod[w])))
        if pool is None:
            pool = pools[(0, int(tod[w]))]
        rows[w] = pool[rng.integers(0, len(pool), (B, M))]
    b["rows"] = rows
    return b


def simulate(b, model, lam, sig, noise):
    W, B, di = b["W"], b["B"], b["di"]
    E = model["E"][(noise, di)]
    alpha = model["alpha"][di].astype("float32")
    beta = (lam * model["beta"][di]).astype("float32")
    rmin = model["rmin"][di]
    hist, dt = b["hist"], b["dt"]
    P = np.full((W, B, K1, M), np.nan, np.float32)
    for j_bus in range(B):
        ex = b["exists"][:, j_bus]
        if not ex.any():
            continue
        kc, kl, kf = b["k_cur"][:, j_bus], b["k_last"][:, j_bus], b["k_first"][:, j_bus]
        pre, tp, frac = b["pre"][:, j_bus], b["t_ping"][:, j_bus], b["frac"][:, j_bus]
        wi = np.where(ex & pre)[0]
        if len(wi):
            T0 = np.repeat((tp[wi] + b["travel_first"][wi, j_bus])[:, None], M, 1).astype("float32")
            term = b["terminal"][wi, j_bus]
            if term.any():
                last = np.repeat(hist[wi, kf[wi]][:, None], M, 1)
                if j_bus > 0:
                    ahead = P[wi[:, None], np.arange(j_bus)[None, :], kf[wi][:, None], :]
                    last = np.fmax(last, np.where(np.isfinite(ahead), ahead, -np.inf).max(1))
                dep = last + b["hmed_first"][wi, j_bus][:, None]
                T0 = np.where(term[:, None] & np.isfinite(dep), np.fmax(T0, dep), T0)
            P[wi, j_bus, kf[wi], :] = T0
        for j in range(K):
            part = ex & ~pre & (kc == j) & (j < kl)
            full = ex & (j < kl) & ((~pre & (kc < j)) | (pre & (kf <= j)))
            act = part | full
            if not act.any():
                continue
            wi = np.where(act)[0]
            isp = part[wi][:, None]
            Te = P[wi, j_bus, j, :]
            prev = np.repeat(hist[wi, j][:, None], M, 1)
            if j_bus > 0:
                Pa = P[wi, :j_bus, j, :]
                Pa = np.where(Pa <= Te[:, None, :], Pa, -np.inf)
                prev = np.maximum(prev, Pa.max(1))
            h = Te - prev
            hp = b["h_entry"][wi, j_bus]
            hp = np.where(np.isfinite(hp), hp, b["hmed_cur"][wi, j_bus])
            h = np.where(isp, hp[:, None], h)
            h = np.where(np.isfinite(h), h, 30.0)
            tstart = np.where(isp, tp[wi][:, None], Te)
            hour = (np.floor(tstart / 60).astype(int)) % 24
            R = alpha[j][hour, dt[wi][:, None]] + beta[j] * np.clip(h, H_LO, H_HI) \
                + sig * E[b["rows"][wi, j_bus, :], j]
            R = np.maximum(R, rmin[j])
            P[wi, j_bus, j + 1, :] = np.where(isp, tp[wi][:, None] + (1 - frac[wi])[:, None] * R, Te + R)
    return P


def outcome_headways(P, b, w, bus, kS):
    """Simulated headway at the target for each case: its bus's arrival minus the latest
    earlier arrival there (observed before issue, or any other simulated bus)."""
    out = np.full((len(w), M), np.nan, np.float32)
    for c0 in range(0, len(w), 1000):
        sl = slice(c0, c0 + 1000)
        ww, bb, kk = w[sl], bus[sl], kS[sl]
        # The outcome is the bus's first arrival after the issue time (as in build_dataset).
        T = np.maximum(P[ww, bb, kk, :], b["tw"][ww][:, None].astype("float32"))
        Pc = P[ww, :, kk, :].copy()
        Pc[np.arange(len(ww)), bb, :] = np.nan
        Pc = np.where(Pc <= T[:, None, :], Pc, -np.inf)
        prev = np.maximum(b["hist"][ww, kk][:, None], Pc.max(1))
        out[sl] = T - prev
    return out


def realized(name, cases):
    """Realized headway at the target (for the rank diagnostic only)."""
    if "headway_min" in cases:
        return cases.headway_min.to_numpy()
    c = pd.read_parquet(D / "cases_79.parquet", columns=KEY + ["headway_min"])
    return cases[KEY].merge(c, on=KEY, how="left").headway_min.to_numpy()


def run(name, settings, sds, cases=None, log_every=25):
    """For every case of a split and every setting: bunched-member counts per dressing
    width (k), usable members (n), and the realized headway's rank in the ensemble (pit)."""
    t0 = time.time()
    model = load_model()
    with open(RES / f"dwell_states_{name}.pkl", "rb") as fh:
        st = pickle.load(fh)
    cases = load_cases(name) if cases is None else cases
    cases = cases.assign(direction=cases.stpid.map({s: v[0] for s, v in TARGET_K.items()}),
                         kS=cases.stpid.map({s: v[1] for s, v in TARGET_K.items()}))
    h_obs = realized(name, cases).astype("float32")
    n_c = len(cases)
    kcnt = {i: np.zeros((n_c, len(sds)), np.float32) for i in range(len(settings))}
    ncnt = {i: np.zeros(n_c, np.int16) for i in range(len(settings))}
    pit = {i: np.full(n_c, np.nan, np.float32) for i in range(len(settings))}
    hmed = {i: np.full(n_c, np.nan, np.float32) for i in range(len(settings))}
    found = np.zeros(n_c, bool)
    for n_b, (d, day, wt, H, s) in enumerate(batches(st)):
        cm = cases[(cases.direction == d) & cases.issue_utc.isin(wt)]
        if cm.empty:
            continue
        seed = [SEED, DIRS.index(d), int(day.replace("-", "")), int(wt[0].value // 10 ** 9 % 100000)]
        b = pack(d, day, wt, H, s, model, np.random.default_rng(seed))
        wpos = pd.Series(np.arange(b["W"]), index=wt)
        w = wpos.reindex(cm.issue_utc).to_numpy()
        lut = {(wv, v): j for wv in range(b["W"]) for j, v in enumerate(b["vid"][wv]) if v}
        bus = np.array([lut.get((wv, v), -1) for wv, v in zip(w, cm.vid.to_numpy())])
        ok = bus >= 0
        idx = cm.index.to_numpy()[ok]
        found[idx] = True
        for i, (lam, sig, noise) in enumerate(settings):
            P = simulate(b, model, lam, sig, noise)
            hm = outcome_headways(P, b, w[ok], bus[ok], cm.kS.to_numpy()[ok].astype(int))
            del P
            fin = np.isfinite(hm)
            ncnt[i][idx] = fin.sum(1)
            for j, sd in enumerate(sds):
                if sd > 0:
                    kcnt[i][idx, j] = np.where(fin, ndtr((BUNCH - np.where(fin, hm, 99)) / sd), 0).sum(1)
                else:
                    kcnt[i][idx, j] = (fin & (hm < BUNCH)).sum(1)
            ho = h_obs[idx][:, None]
            pit[i][idx] = np.where(fin.any(1), (fin & (hm < ho)).sum(1) / np.maximum(fin.sum(1), 1), np.nan)
            hmed[i][idx] = np.nanmedian(np.where(fin, hm, np.nan), 1)
        if n_b % log_every == 0:
            print(f"  [{name}] batch {n_b} {d} {day}: {ok.sum()}/{len(cm)} cases found, B={b['B']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print(f"[{name}] simulated {found.mean():.1%} of {n_c:,} cases ({time.time() - t0:.0f}s)", flush=True)
    return cases, dict(k=kcnt, n=ncnt, pit=pit, hmed=hmed), found


# ------------------------------------------------------------------ probabilities and scores

def prob(k, n, trailing, m_blend):
    """Share of members bunched, shrunk toward the trailing climatology with m pseudo-members."""
    p = (k + m_blend * trailing) / (n + m_blend) if m_blend > 0 else k / np.maximum(n, 1)
    p = np.where(n > 0, p, trailing)
    return np.clip(p, P_MIN, P_MAX)


def ign(p, y):
    return -np.log2(np.where(y, p, 1 - p))


# Round 1 (results/dwell_tune_grid_round1.csv): noise {full, idio} x sig {0.8, 1.0, 1.25} x
# lam {0, 1, 2}, sd {0, 0.25, 0.5, 1}. Its best put lam, sig and sd all on the grid's edge and
# found full and idio residuals tied (0.59283 vs 0.59276 bits), so round 2, still on the tune
# split and before anything was declared or scored, keeps idio and extends the three edges.
SIM_GRID = [(lam, sig, "idio") for sig in (0.5, 0.65, 0.8, 1.0) for lam in (0.0, 1.0, 2.0, 3.0, 4.0)]


def twin_lam(lam):
    """The comparison run: feedback off if the chosen run has it, on (fitted size) if not."""
    return 0.0 if lam > 0 else 1.0
SD_GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
M_GRID = [0, 20, 50, 100, 200, 400]


def evaluate_all(out, extra=()):
    """Skill vs trailing climatology for every model, then the dwell ensemble paired against
    each other forecast on the same cases (frozen.evaluate: whole-day bootstrap, Bonferroni)."""
    from analysis.models.analogs import frozen as F
    parts = [F.evaluate(out, ["trailing", "analog", *extra, "dwell", "dwell_twin"], ref="trailing")]
    for ref in ["analog", "dwell_twin", *extra]:
        name = "twin" if ref == "dwell_twin" else ref
        parts.append(F.evaluate(out, [ref, "dwell"], ref=ref).query("model == 'dwell'")
                     .assign(model=f"dwell vs {name}"))
    return pd.concat(parts, ignore_index=True)


def verdict(lo, hi):
    """The rule declared before scoring: the paired Bonferroni ignorance interval decides."""
    return np.where(lo > 0, "beats", np.where(hi < 0, "worse", "can't tell"))


def sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def tune(limit_days=None):
    t0 = time.time()
    cases = load_cases("tune")
    if limit_days:
        # Smoke test: the first full service days (the first "day" is Sep 30's after-midnight tail).
        keep = sorted(cases.service_date.unique())[1:1 + limit_days]
        cases = cases[cases.service_date.isin(keep)].reset_index(drop=True)
    cases, r, found = run("tune", SIM_GRID, SD_GRID, cases=cases)
    y = cases.bunched.to_numpy().astype(bool)
    tr = cases.trailing.to_numpy()
    lead = cases.lead.to_numpy()
    rows = []
    for i, (lam, sig, noise) in enumerate(SIM_GRID):
        for j, sd in enumerate(SD_GRID):
            for mb in M_GRID:
                p = prob(r["k"][i][:, j], r["n"][i], tr, mb)
                g = ign(p, y)
                row = dict(lam=lam, sig=sig, noise=noise, sd=sd, m=mb, ign=g.mean(), brier=((p - y) ** 2).mean())
                for L in (5, 10, 20, 40):
                    row[f"ign_{L}"] = g[lead == L].mean()
                rows.append(row)
    grid = pd.DataFrame(rows).sort_values("ign")
    tag = "" if not limit_days else f"_first{limit_days}days"
    grid.to_csv(RES / f"dwell_tune_grid{tag}.csv", index=False)
    best = grid.iloc[0]
    i_best = SIM_GRID.index((best.lam, best.sig, best.noise))
    i_twin = SIM_GRID.index((twin_lam(best.lam), best.sig, best.noise))
    j_sd = SD_GRID.index(best.sd)
    out = cases[KEY + ["service_date", "bunched", "trailing", "analog", "miles_from_start", "h0"]].copy()
    out["dwell"] = prob(r["k"][i_best][:, j_sd], r["n"][i_best], tr, best.m)
    out["dwell_twin"] = prob(r["k"][i_twin][:, j_sd], r["n"][i_twin], tr, best.m)
    out["sim_found"] = found
    out["pit"] = r["pit"][i_best]
    out["h_sim_median"] = r["hmed"][i_best]
    out.to_parquet(RES / f"dwell_forecasts_tune{tag}.parquet", index=False)
    if not limit_days:
        choice = dict(lam=float(best.lam), sig=float(best.sig), noise=str(best.noise), sd=float(best.sd),
                      m=float(best.m), members=M, tuned_on="2026-10-01..2026-10-23 (archive inputs and truth)",
                      run_time_model="archive training split (2024, 2025, Sep 2026)", ign_tune=float(best.ign),
                      twin=dict(lam=twin_lam(best.lam), note="same settings with the feedback switched"),
                      simulated_share_tune=float(found.mean()))
        (RES / "dwell_choice.json").write_text(json.dumps(choice, indent=2))
    ev = evaluate_all(out)
    ev.to_csv(RES / f"dwell_tune_scores{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nBest 12 settings by mean ignorance on the tune split:")
    print(grid.head(12).round(5).to_string(index=False))
    print("\nBest post-processing for each simulation setting:")
    print(grid.groupby(["noise", "sig", "lam"]).head(1).sort_values(["noise", "sig", "lam"]).round(5)
          .to_string(index=False))
    print(f"\nChosen: {best.to_dict()}")
    print("\nTune scores (settings chosen on this split, so optimistic):")
    print(ev[["model", "lead", "cases", "brier_skill", "bss_lo", "bss_hi", "ign_gain_bits", "gain_lo", "gain_hi"]]
          .round(4).to_string(index=False))
    q = np.histogram(out.pit.dropna(), bins=10, range=(0, 1))[0]
    print("\nRank of the realized headway in the ensemble (deciles; flat = well spread):", (q / q.sum()).round(3))
    print(f"done ({time.time() - t0:.0f}s)")


DECLARATION = dict(
    status="declared post-freeze run (E2 challenger: dwell-feedback simulator ensemble); "
           "the frozen analogs stay the model of record (F4)",
    primary="dwell vs analog: paired ignorance gain per lead (5, 10, 20, 40 min) on the same cases, "
            "frozen.evaluate (1000 whole-day bootstrap draws, Bonferroni over 4 leads = 98.75%)",
    rule="per lead and period: 'beats' if the paired Bonferroni ignorance interval is above zero, 'worse' if "
         "below, \"can't tell\" if it straddles zero; Brier skill reported beside it",
    secondary="feedback on vs off: the chosen run against its twin with the feedback switched (same random "
              "numbers), same rule",
    descriptive="dwell vs boosting (F13) and vs the calibrated analogs (F11), same cases, no verdict; after "
                "scoring, dwell_explain.py splits the scored cases by situations known at issue time (leader "
                "already past the target or not, already bunched or not, distance from the start), also no "
                "verdict",
    periods="test week Oct 24-30 (archive inputs and truth); live Nov 3-Dec 7 (replayed from thinned "
            "5-min logger snapshots, 30-s truth); each scored once",
    fallback="cases whose bus is missing from the issue-time state get the trailing climatology")


def declare():
    """Write the comparison and verdict rule into dwell_choice.json before anything is scored."""
    path = RES / "dwell_choice.json"
    ch = json.loads(path.read_text())
    if "declared" in ch:
        raise SystemExit("already declared")
    if (FC / "dwell_forecasts_test.parquet").exists() or (FC / "dwell_forecasts_live.parquet").exists():
        raise SystemExit("scores already exist; a declaration now would not be a declaration")
    stamp = pd.Timestamp.now(tz=TZ).strftime("%Y-%m-%d %H:%M %Z")
    ch["declared"] = dict(at=stamp, code_sha256_16=sha(__file__), **DECLARATION)
    path.write_text(json.dumps(ch, indent=2))
    with open(RES / "dwell_scoring_log.txt", "a") as fh:
        fh.write(f"{stamp}  declared before scoring (dwell_choice.json sha256 {sha(path)}, dwell_sim.py "
                 f"{sha(__file__)}): {DECLARATION['primary']}. Rule: {DECLARATION['rule']}.\n")
    print(json.dumps(ch, indent=2))


def score(force=False):
    """Test week and live period, once, with the settings chosen on tune."""
    t0 = time.time()
    ch = json.loads((RES / "dwell_choice.json").read_text())
    if "declared" not in ch:
        raise SystemExit("run `python -m analysis.models.simulator.dwell_sim declare` first")
    if (RES / "dwell_scores.csv").exists() and not force:
        raise SystemExit("already scored once (results/dwell_scores.csv exists)")
    if ch["declared"]["code_sha256_16"] != sha(__file__):
        raise SystemExit("dwell_sim.py changed after the declaration")
    settings = [(ch["lam"], ch["sig"], ch["noise"]), (ch["twin"]["lam"], ch["sig"], ch["noise"])]
    on = "dwell" if ch["lam"] > 0 else "dwell_twin"
    off = "dwell_twin" if on == "dwell" else "dwell"
    allres = []
    for name in ("test", "live"):
        cases, r, found = run(name, settings, [ch["sd"]])
        tr = cases.trailing.to_numpy()
        out = cases[KEY + ["service_date", "bunched", "trailing", "analog", "miles_from_start", "h0"]].copy()
        out["dwell"] = prob(r["k"][0][:, 0], r["n"][0], tr, ch["m"])
        out["dwell_twin"] = prob(r["k"][1][:, 0], r["n"][1], tr, ch["m"])
        bo = pd.read_parquet(FC / f"boost_forecasts_{name}.parquet", columns=KEY + ["boost", "analog_cal"])
        out = out.merge(bo, on=KEY, how="left", validate="one_to_one")
        assert out[["boost", "analog_cal"]].notna().all().all(), "boost/analog_cal missing for some cases"
        out["sim_found"] = found
        out["pit"] = r["pit"][0]
        out["h_sim_median"] = r["hmed"][0]
        out.to_parquet(FC / f"dwell_forecasts_{name}.parquet", index=False)
        ev = evaluate_all(out, extra=("boost", "analog_cal"))
        from analysis.models.analogs import frozen as F
        fb = F.evaluate(out, [off, on], ref=off).query(f"model == '{on}'").assign(model="feedback on vs off")
        ev = pd.concat([ev, fb], ignore_index=True).assign(period=name)
        paired = ev.model.str.contains(" vs ")
        ev["verdict"] = np.where(paired & ev.model.isin(["dwell vs analog", "feedback on vs off"]),
                                 verdict(ev.gain_lo_bonf, ev.gain_hi_bonf), "")
        allres.append(ev)
        stamp = pd.Timestamp.now(tz=TZ).strftime("%Y-%m-%d %H:%M %Z")
        with open(RES / "dwell_scoring_log.txt", "a") as fh:
            fh.write(f"{stamp}  {name}: dwell ensemble scored once with dwell_choice.json (sha256 "
                     f"{sha(RES / 'dwell_choice.json')}), a declared post-freeze run ({len(out):,} cases, "
                     f"{found.mean():.1%} simulated; the rest get the trailing climatology)\n")
    res = pd.concat(allres, ignore_index=True)
    res.to_csv(RES / "dwell_scores.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["period", "model", "ref", "lead", "cases", "brier_skill", "bss_lo_bonf", "bss_hi_bonf",
            "ign_gain_bits", "gain_lo", "gain_hi", "gain_lo_bonf", "gain_hi_bonf", "verdict"]
    print(res[cols].round(4).to_string(index=False))
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "tune" and len(sys.argv) > 2:
        tune(limit_days=int(sys.argv[2]))
    else:
        {"fit": fit, "states": build_states, "tune": tune, "declare": declare, "score": score}[step]()
