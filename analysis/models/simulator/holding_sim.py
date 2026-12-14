"""
Holding what-if in the dwell simulator (F14). The talk said the forecasts give "about 10 minutes'
warning: time for a dispatcher to hold a bus". This checks the second half in the simulator: hold
the following bus (the case's own bus) for H minutes at its next timing stop whenever the
10-minute forecast of bunching passes a threshold, and compare with no hold, same cases, same
random numbers.

    python -m analysis.models.simulator.holding_sim check       # seed 0, no hold: reproduce the scored dwell forecasts;
                                         # a 0-minute hold must reproduce the no-hold run
    python -m analysis.models.simulator.holding_sim run         # hold copies for every 10-minute case, test and live
    python -m analysis.models.simulator.holding_sim summarize   # tables with whole-day bootstrap intervals
    python -m analysis.models.simulator.holding_sim swaps       # post hoc: how often close buses swap order, sim vs real

Settings come from results/holding_declared.json, written (2026-12-09 09:15 CST) before this
script existed. analysis/dwell_sim.py is imported unchanged; simulate_hold() below is its
simulate() with one held bus per world added. Each hold is simulated alone: a copy of the case's
world (same buses, same residual-trip draws) in which only the case's bus is held.

Writes results/holding_cases_{test,live}.parquet, results/holding_summary.csv,
results/holding_log.txt
"""

import sys

from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401
FC = path("forecasts")  # results/forecasts: the published forecasts
FC.mkdir(parents=True, exist_ok=True)


sys.dont_write_bytecode = True  # leave analysis/__pycache__ alone

import hashlib  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import ndtr  # noqa: E402
from analysis.models.simulator import dwell_sim as DS  # noqa: E402

RES = DS.RES
DECL = RES / "holding_declared.json"
LOG = RES / "holding_log.txt"
K, K1, M = DS.K, DS.K1, DS.M
CHUNK = 128   # hold copies per simulation call (memory)
WORLD_KEYS = ["tw", "hist", "dt", "hour", "exists", "t_ping", "k_cur", "k_first", "k_last", "frac", "pre",
              "terminal", "dist_first", "h_entry", "vid", "travel_first", "hmed_first", "hmed_cur", "rows"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def log(msg):
    stamp = pd.Timestamp.now(tz=DS.TZ).strftime("%Y-%m-%d %H:%M %Z")
    line = f"{stamp}  {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def declared():
    return json.loads(DECL.read_text())


def load_period(name, lead):
    """The scored F14 cases at one lead, with their target's direction and timing-stop index."""
    c = pd.read_parquet(FC / f"dwell_forecasts_{name}.parquet")
    c = c[c.lead == lead].reset_index(drop=True)
    c["direction"] = c.stpid.map({s: v[0] for s, v in DS.TARGET_K.items()})
    c["kS"] = c.stpid.map({s: v[1] for s, v in DS.TARGET_K.items()}).astype(int)
    return c


# ------------------------------------------------------------------ simulation with a hold

def simulate_hold(b, model, lam, sig, noise, hold=None):
    """dwell_sim.simulate, plus at most one held bus per world.

    hold: dict(bus=(W,) bus index or -1, ks=(W,) target stop, H=(W,) minutes). The held bus
    waits H minutes at the first timing stop it reaches at or after the issue time, if that stop
    is upstream of the target (decided per member). Its passage there is recorded at its
    departure, and everything downstream follows the simulator as fitted. With hold=None the
    arithmetic is exactly simulate()'s.

    Returns P (W, B, K1, M) and, with a hold, per world and member: held (bool), h_at (its
    headway on arrival at the hold stop, as the simulator measures headway), k_at (the hold
    stop) and t_at (its arrival there, minutes after the issue time)."""
    W, B, di = b["W"], b["B"], b["di"]
    E = model["E"][(noise, di)]
    alpha = model["alpha"][di].astype("float32")
    beta = (lam * model["beta"][di]).astype("float32")
    rmin = model["rmin"][di]
    hist, dt = b["hist"], b["dt"]
    P = np.full((W, B, K1, M), np.nan, np.float32)
    if hold is not None:
        hb_bus, hb_ks, hb_H = hold["bus"], hold["ks"], hold["H"]
        tw = b["tw"]
        rec = dict(held=np.zeros((W, M), bool), h_at=np.full((W, M), np.nan, np.float32),
                   k_at=np.full((W, M), -1, np.int16), t_at=np.full((W, M), np.nan, np.float32))

    def apply_hold(Pn, wi, ks, j_bus):
        """Add the hold to the arrivals Pn (len(wi), M) at stops ks (len(wi),) where it applies."""
        sel = hb_bus[wi] == j_bus
        if not sel.any():
            return Pn
        cond = sel[:, None] & ~rec["held"][wi] & (Pn >= tw[wi][:, None]) & (ks < hb_ks[wi])[:, None]
        if not cond.any():
            return Pn
        # Headway on arrival, measured as the simulator does: buses ahead (already run) and the
        # latest observed passage.
        prev = np.repeat(hist[wi, ks][:, None], M, 1)
        if j_bus > 0:
            Pa = P[wi[:, None], np.arange(j_bus)[None, :], ks[:, None], :]
            Pa = np.where(Pa <= Pn[:, None, :], Pa, -np.inf)
            prev = np.maximum(prev, Pa.max(1))
        h = Pn - prev
        h = np.where(np.isfinite(h), h, 30.0)
        rec["h_at"][wi] = np.where(cond, h, rec["h_at"][wi])
        rec["k_at"][wi] = np.where(cond, ks[:, None], rec["k_at"][wi])
        rec["t_at"][wi] = np.where(cond, Pn - tw[wi][:, None], rec["t_at"][wi])
        rec["held"][wi] = rec["held"][wi] | cond
        return Pn + np.where(cond, hb_H[wi][:, None], 0.0)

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
            if hold is not None:
                T0 = apply_hold(T0, wi, kf[wi], j_bus)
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
            R = alpha[j][hour, dt[wi][:, None]] + beta[j] * np.clip(h, DS.H_LO, DS.H_HI) \
                + sig * E[b["rows"][wi, j_bus, :], j]
            R = np.maximum(R, rmin[j])
            Pn = np.where(isp, tp[wi][:, None] + (1 - frac[wi])[:, None] * R, Te + R)
            if hold is not None:
                Pn = apply_hold(Pn, wi, np.full(len(wi), j + 1), j_bus)
            P[wi, j_bus, j + 1, :] = Pn
    return (P, rec) if hold is not None else P


def expand(b, src):
    """A batch whose world c is a copy of world src[c] (same buses, same residual-trip draws)."""
    bx = dict(b)
    for k in WORLD_KEYS:
        bx[k] = b[k][src]
    bx["wt"] = b["wt"][src]
    bx["W"] = len(src)
    return bx


def allbus_headways(Pk, tw, histk):
    """Headway of every bus at one stop, per copy: Pk (C, B, M) arrivals there, tw (C,) issue
    times, histk (C,) latest observed passage. For each bus this is dwell_sim.outcome_headways:
    its arrival (not before the issue time) minus the latest earlier arrival of any other bus or
    the observed passage. NaN where a bus does not reach the stop."""
    C, B, _ = Pk.shape
    out = np.full(Pk.shape, np.nan, np.float32)
    tw32 = tw.astype("float32")[:, None]
    for i in range(B):
        T = np.maximum(Pk[:, i, :], tw32)
        Pc = Pk.copy()
        Pc[:, i, :] = np.nan
        Pc = np.where(Pc <= T[:, None, :], Pc, -np.inf)
        prev = np.maximum(histk[:, None], Pc.max(1))
        out[:, i, :] = T - prev
    return out


def nanmean_rows(x, ok):
    n = ok.sum(1)
    return np.where(n > 0, np.where(ok, x, 0).sum(1) / np.maximum(n, 1), np.nan)


def bunched(h, sd):
    """Per member: 1 if bunched (raw) or the 1-minute dressing Phi((2 - h) / sd); NaN-safe (0)."""
    fin = np.isfinite(h)
    hh = np.where(fin, h, 99.0)
    if sd > 0:
        return np.where(fin, ndtr((DS.BUNCH - hh) / sd), 0.0)
    return (fin & (hh < DS.BUNCH)).astype(float)


def case_outcomes(P0, b, P1, rec, w, bus, kS, sd):
    """Outcomes for hold copies c = 0..C-1 of worlds w with held buses bus and targets kS."""
    C, B = len(w), b["B"]
    cc, bb = np.arange(C), np.arange(B)
    tw, histk = b["tw"][w], b["hist"][w, kS]
    H0 = allbus_headways(P0[w[:, None], bb[None, :], kS[:, None], :], tw, histk)
    H1 = allbus_headways(P1[cc[:, None], bb[None, :], kS[:, None], :], tw, histk)
    h0, h1 = H0[cc, bus], H1[cc, bus]
    fin = np.isfinite(h0) & np.isfinite(h1)
    out = dict(n_fin=fin.sum(1), h_case0=nanmean_rows(h0, fin), h_case1=nanmean_rows(h1, fin))
    for tag, s in (("", 0.0), ("_dr", sd)):
        out[f"bun0{tag}"] = nanmean_rows(bunched(h0, s), fin)
        out[f"bun1{tag}"] = nanmean_rows(bunched(h1, s), fin)
        out[f"net0{tag}"] = bunched(H0, s).sum(1).mean(1)
        out[f"net1{tag}"] = bunched(H1, s).sum(1).mean(1)
    # The next tracked bus behind, in route order at the issue time, whose pattern reaches the target.
    ex, kfst, klst, pre = b["exists"][w], b["k_first"][w], b["k_last"][w], b["pre"][w]
    serves = ex & (klst >= kS[:, None]) & (~pre | (kfst <= kS[:, None])) & (bb[None, :] > bus[:, None])
    has = serves.any(1)
    jb = np.where(has, serves.argmax(1), 0)
    g0, g1 = H0[cc, jb], H1[cc, jb]
    okb = has[:, None] & np.isfinite(g0) & np.isfinite(g1)
    out["behind"] = okb.any(1)
    out["beh_h0"] = nanmean_rows(g0, okb)
    out["beh_h1"] = nanmean_rows(g1, okb)
    for tag, s in (("", 0.0), ("_dr", sd)):
        out[f"beh_bun0{tag}"] = nanmean_rows(bunched(g0, s), okb)
        out[f"beh_bun1{tag}"] = nanmean_rows(bunched(g1, s), okb)
    # Mean wait at the target for a rider arriving between the leader's and the next bus's arrivals.
    okw = okb & fin & ((h0 + g0) > 0) & ((h1 + g1) > 0)
    out["wait0"] = nanmean_rows((h0 ** 2 + g0 ** 2) / (2 * (h0 + g0)), okw)
    out["wait1"] = nanmean_rows((h1 ** 2 + g1 ** 2) / (2 * (h1 + g1)), okw)
    # Delay of the held bus at the target and at its last simulated timing stop.
    a0, a1 = P0[w, bus, kS, :], P1[cc, bus, kS, :]
    oka = np.isfinite(a0) & np.isfinite(a1)
    out["dT_target"] = nanmean_rows(a1 - a0, oka)
    kl = b["k_last"][w, bus]
    e0, e1 = P0[w, bus, kl, :], P1[cc, bus, kl, :]
    oke = np.isfinite(e0) & np.isfinite(e1)
    out["dT_end"] = nanmean_rows(e1 - e0, oke)
    # The hold itself: share of members held, headway on arrival there (riders' stand-in), where, when.
    held = rec["held"]
    out["held_share"] = held.mean(1)
    out["h_hold"] = nanmean_rows(rec["h_at"], held)
    out["stops_to_target"] = nanmean_rows(kS[:, None] - rec["k_at"], held)
    out["t_hold"] = nanmean_rows(rec["t_at"], held)
    return out


def batches_with_cases(name, cases, seed, model):
    """dwell_sim's batches, packed with dwell_sim's seed recipe (seed in place of SEED), for the
    batches holding at least one case. Skipping a batch changes no other batch's draws."""
    with open(RES / f"dwell_states_{name}.pkl", "rb") as fh:
        st = pickle.load(fh)
    for d, day, wt, H, s in DS.batches(st):
        cm = cases[(cases.direction == d) & cases.issue_utc.isin(wt)]
        if cm.empty:
            continue
        rs = [seed, DS.DIRS.index(d), int(day.replace("-", "")), int(wt[0].value // 10 ** 9 % 100000)]
        b = DS.pack(d, day, wt, H, s, model, np.random.default_rng(rs))
        wpos = pd.Series(np.arange(b["W"]), index=wt)
        w = wpos.reindex(cm.issue_utc).to_numpy()
        lut = {(wv, v): j for wv in range(b["W"]) for j, v in enumerate(b["vid"][wv]) if v}
        bus = np.array([lut.get((wv, v), -1) for wv, v in zip(w, cm.vid.to_numpy())])
        yield d, day, b, cm, w, bus


# ------------------------------------------------------------------ steps

def check(h0_batches_live=30):
    """(1) seed 0, no hold, reproduces the scored dwell forecasts at 10 min; (2) simulate_hold with
    no hold equals dwell_sim.simulate, and a 0-minute hold equals the no-hold run, exactly."""
    t0 = time.time()
    decl, ch = declared(), json.loads((RES / "dwell_choice.json").read_text())
    model = DS.load_model()
    lam, sig, noise, sd, mb = ch["lam"], ch["sig"], ch["noise"], ch["sd"], ch["m"]
    log(f"check start: holding_declared.json sha256 {sha(DECL)}, holding_sim.py {sha(__file__)}, "
        f"dwell_sim.py {sha(DS.__file__)} (declared F14 code {ch['declared']['code_sha256_16']})")
    for name in ("test", "live"):
        cases = load_period(name, decl["lead"])
        p_new = np.full(len(cases), np.nan)
        same_sim, same_h0, n_b = True, True, 0
        for d, day, b, cm, w, bus in batches_with_cases(name, cases, decl["check_seed"], model):
            ok = bus >= 0
            P0 = simulate_hold(b, model, lam, sig, noise)
            if n_b < 5:
                same_sim &= np.array_equal(P0, DS.simulate(b, model, lam, sig, noise), equal_nan=True)
            hm = DS.outcome_headways(P0, b, w[ok], bus[ok], cm.kS.to_numpy()[ok])
            fin = np.isfinite(hm)
            k = np.zeros(ok.sum(), np.float32)
            k[:] = np.where(fin, ndtr((DS.BUNCH - np.where(fin, hm, 99)) / sd), 0).sum(1)
            n = fin.sum(1).astype(np.int16)
            p_new[cm.index.to_numpy()[ok]] = DS.prob(k, n, cm.trailing.to_numpy()[ok], mb)
            if name == "test" or n_b < h0_batches_live:
                src, hb, ks = w[ok], bus[ok], cm.kS.to_numpy()[ok]
                for c0 in range(0, len(src), CHUNK):
                    sl = slice(c0, c0 + CHUNK)
                    bx = expand(b, src[sl])
                    P1, rec = simulate_hold(bx, model, lam, sig, noise,
                                            hold=dict(bus=hb[sl], ks=ks[sl], H=np.zeros(len(src[sl]))))
                    same_h0 &= np.array_equal(P1, P0[src[sl]], equal_nan=True)
            n_b += 1
        diff = np.nanmax(np.abs(p_new - cases.dwell.to_numpy()))
        missing = int(np.isnan(p_new).sum())
        log(f"check {name}: {len(cases):,} cases at {decl['lead']} min, {n_b} batches; scored dwell forecasts "
            f"reproduced with seed {decl['check_seed']}: max |diff| {diff:.2e}, {missing} not simulated; "
            f"simulate_hold == dwell_sim.simulate (first 5 batches): {same_sim}; 0-min hold == no hold "
            f"({'all' if name == 'test' else f'first {h0_batches_live}'} batches): {same_h0} "
            f"({time.time() - t0:.0f}s)")
        if not (diff < 1e-6 and missing == 0 and same_sim and same_h0):
            raise SystemExit("check failed")


def run():
    t0 = time.time()
    decl, ch = declared(), json.loads((RES / "dwell_choice.json").read_text())
    model = DS.load_model()
    sig, noise, sd = decl["simulator"]["sig"], decl["simulator"]["noise"], decl["dressing_sd_sensitivity"]
    assert (sig, noise, decl["simulator"]["lam_primary"]) == (ch["sig"], ch["noise"], ch["lam"])
    lams = [decl["simulator"]["lam_primary"], decl["simulator"]["lam_sensitivity"]]
    Hs = decl["hold_minutes"]
    log(f"run start: holding_declared.json sha256 {sha(DECL)}, holding_sim.py {sha(__file__)}, "
        f"seed {decl['eval_seed']}, lam {lams}, holds {Hs} min")
    keep = ["issue_utc", "vid", "stpid", "lead", "service_date", "direction", "kS", "bunched", "trailing",
            "analog", "dwell", "h0", "miles_from_start"]
    for name in ("test", "live"):
        cases = load_period(name, decl["lead"])
        parts = []
        for lam in lams:
            n_b, n_copies = 0, 0
            for d, day, b, cm, w, bus in batches_with_cases(name, cases, decl["eval_seed"], model):
                ok = bus >= 0
                P0 = simulate_hold(b, model, lam, sig, noise)
                src = np.tile(w[ok], len(Hs))
                hb = np.tile(bus[ok], len(Hs))
                ks = np.tile(cm.kS.to_numpy()[ok], len(Hs))
                Hv = np.repeat(np.asarray(Hs, float), ok.sum())
                idx = np.tile(cm.index.to_numpy()[ok], len(Hs))
                for c0 in range(0, len(src), CHUNK):
                    sl = slice(c0, c0 + CHUNK)
                    bx = expand(b, src[sl])
                    P1, rec = simulate_hold(bx, model, lam, sig, noise, hold=dict(bus=hb[sl], ks=ks[sl], H=Hv[sl]))
                    o = case_outcomes(P0, b, P1, rec, src[sl], hb[sl], ks[sl], sd)
                    df = cases.loc[idx[sl], keep].reset_index(drop=True)
                    parts.append(df.assign(lam=lam, H=Hv[sl], found=True, **o))
                    n_copies += len(src[sl])
                if (~ok).any():
                    parts.append(cases.loc[cm.index[~ok], keep].assign(lam=lam, found=False))
                n_b += 1
                if n_b % 50 == 0:
                    print(f"  [{name}] lam {lam}: batch {n_b}, {n_copies:,} hold copies ({time.time() - t0:.0f}s)",
                          flush=True)
            log(f"run {name} lam {lam}: {n_b} batches, {n_copies:,} hold copies ({time.time() - t0:.0f}s)")
        out = pd.concat(parts, ignore_index=True)
        out.to_parquet(RES / f"holding_cases_{name}.parquet", index=False)
        log(f"wrote results/holding_cases_{name}.parquet ({len(out):,} rows)")


# ------------------------------------------------------------------ post hoc: swaps

def swaps():
    """Post hoc, added 2026-12-09 after seeing the hold results; not in the declaration.

    The held bus's own bunching barely fell because close buses often swap order before the target
    in the simulator. This compares how often they swap there (no-hold run, seed 1, lam 2) with the
    real arrivals (live: the 30-s logger truth; test week: the archive). For each 10-minute case:
    L = the nearest bus ahead of the case bus in route order at the issue time that the simulator
    runs to the target, X = the nearest bus behind it whose pattern reaches the target. Real
    arrivals are each bus's first arrival at the target after the issue time (L within 30 min, the
    case bus and X within 45 min)."""
    import pyarrow.parquet as pq
    t0 = time.time()
    decl, model = declared(), DS.load_model()
    truth = {"live": "headways_logger30_79", "test": "headways_archive_79"}
    rows = []
    for name in ("live", "test"):
        cases = load_period(name, decl["lead"])
        recs = []
        for d, day, b, cm, w, bus in batches_with_cases(name, cases, decl["eval_seed"], model):
            ok = np.where(bus >= 0)[0]
            P0 = simulate_hold(b, model, decl["simulator"]["lam_primary"], decl["simulator"]["sig"],
                               decl["simulator"]["noise"])
            B = b["B"]
            for i in ok:
                wv, j, ks = w[i], bus[i], int(cm.kS.iat[i])
                reach = np.isfinite(P0[wv, :, ks, :]).any(1)
                ahead = [q for q in range(j) if reach[q]]
                behind = [q for q in range(j + 1, B) if b["exists"][wv, q] and b["k_last"][wv, q] >= ks
                          and (not b["pre"][wv, q] or b["k_first"][wv, q] <= ks)]
                L, X = (ahead[-1] if ahead else -1), (behind[0] if behind else -1)
                aC = np.maximum(P0[wv, j, ks], b["tw"][wv])
                r = dict(idx=cm.index[i], vid_L=b["vid"][wv, L] if L >= 0 else "",
                         vid_X=b["vid"][wv, X] if X >= 0 else "")
                if L >= 0:
                    aL = P0[wv, L, ks]
                    f = np.isfinite(aL) & np.isfinite(aC)
                    r["sim_C_before_L"] = (aC[f] < aL[f]).mean() if f.any() else np.nan
                if X >= 0:
                    aX = P0[wv, X, ks]
                    f = np.isfinite(aX) & np.isfinite(aC)
                    r["sim_X_before_C"] = (aX[f] < aC[f]).mean() if f.any() else np.nan
                recs.append(r)
        s = pd.DataFrame(recs).set_index("idx")
        c = cases.join(s, how="inner")
        loc = c.issue_utc.dt.tz_convert(DS.TZ)
        lo = (loc.min() - pd.Timedelta(days=1)).date()
        hi = (loc.max() + pd.Timedelta(days=1)).date()
        h = pq.read_table(DS.D / f"{truth[name]}.parquet", columns=["vid", "stpid", "arr_utc", "service_date"],
                          filters=[("stpid", "in", sorted(DS.TARGET_K)), ("service_date", ">=", lo),
                                   ("service_date", "<=", hi)]).to_pandas()
        h = h[["vid", "stpid", "arr_utc"]].sort_values("arr_utc")

        def first_after(vcol, tol):
            q = c[["issue_utc", "stpid", vcol]].rename(columns={vcol: "vid"}).reset_index()
            q = q[q.vid != ""].sort_values("issue_utc")
            m = pd.merge_asof(q, h, left_on="issue_utc", right_on="arr_utc", by=["vid", "stpid"],
                              direction="forward", allow_exact_matches=False, tolerance=pd.Timedelta(tol))
            return m.set_index("index").arr_utc.reindex(c.index)

        aC, aL, aX = first_after("vid", "45min"), first_after("vid_L", "30min"), first_after("vid_X", "45min")
        okL, okX = aC.notna() & aL.notna(), aC.notna() & aX.notna()
        c["real_C_before_L"] = np.where(okL, (aC < aL).astype(float), np.nan)
        c["real_X_before_C"] = np.where(okX, (aX < aC).astype(float), np.nan)
        for subset, mask in (("all 10-min cases", np.ones(len(c), bool)), ("analogs > 0.3", c.analog > 0.3)):
            for what in ("C_before_L", "X_before_C"):
                both = mask & c[f"real_{what}"].notna() & c[f"sim_{what}"].notna()
                rows.append(dict(period=name, subset=subset,
                                 swap={"C_before_L": "case bus reaches the target before the bus ahead of it",
                                       "X_before_C": "the bus behind reaches the target before the case bus"}[what],
                                 cases=int(both.sum()), real=c.loc[both, f"real_{what}"].mean(),
                                 sim=c.loc[both, f"sim_{what}"].mean()))
        log(f"swaps {name}: {len(c):,} cases; real arrivals found for the bus ahead in {okL.mean():.1%}, "
            f"the bus behind in {okX.mean():.1%} ({time.time() - t0:.0f}s)")
    out = pd.DataFrame(rows)
    out.to_csv(RES / "holding_swaps.csv", index=False)
    log(f"wrote results/holding_swaps.csv (post hoc, not declared; holding_sim.py {sha(__file__)}, which adds "
        f"swaps() to the version that ran check and run)")
    print(out.round(3).to_string(index=False))


# ------------------------------------------------------------------ summary

def summarize(reps=1000):
    decl = declared()
    rows = []
    for name in ("live", "test"):
        c = pd.read_parquet(RES / f"holding_cases_{name}.parquet")
        if (~c.found).any():
            print(f"[{name}] {(~c.found).sum()} cases without their bus in the state (left out)")
        c = c[c.found]
        for lam in sorted(c.lam.unique(), reverse=True):
            for H in decl["hold_minutes"]:
                g = c[(c.lam == lam) & (c.H == H)].reset_index(drop=True)
                uniq, inv = np.unique(g.service_date.astype(str), return_inverse=True)
                S = np.random.default_rng(decl["bootstrap"]["seed"]).integers(0, len(uniq), (reps, len(uniq)))

                def ratio(num, den, num2=None, den2=None):
                    """Ratio of sums (or a ratio of two ratios), whole-day bootstrap 95% interval."""
                    num, den = np.nan_to_num(np.asarray(num, float)), np.asarray(den, float)
                    sums = [np.bincount(inv, x, minlength=len(uniq)) for x in (num, den)]
                    pt, r = sums[0].sum() / sums[1].sum(), sums[0][S].sum(1) / sums[1][S].sum(1)
                    if num2 is not None:
                        num2, den2 = np.nan_to_num(np.asarray(num2, float)), np.asarray(den2, float)
                        s2 = [np.bincount(inv, x, minlength=len(uniq)) for x in (num2, den2)]
                        pt, r = pt / (s2[0].sum() / s2[1].sum()), r / (s2[0][S].sum(1) / s2[1][S].sum(1))
                    return pt, np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)

                held = np.isfinite(g.h_hold.to_numpy())
                beh = g.behind.to_numpy(bool)
                wok = beh & np.isfinite(g.wait0.to_numpy()) & np.isfinite(g.wait1.to_numpy())
                hh = np.where(held, g.h_hold, 0.0)
                for trig in ("analog", "dwell", "all"):
                    for tau in (decl["thresholds"] if trig != "all" else [np.nan]):
                        F = np.ones(len(g), bool) if trig == "all" else (g[trig].to_numpy() > tau)
                        f, fb, fw, fh = (F.astype(float), (F & beh).astype(float), (F & wok).astype(float),
                                         (F & held).astype(float))
                        for ver, t in (("raw", ""), ("dressed", "_dr")):
                            b0, b1 = g[f"bun0{t}"].to_numpy(), g[f"bun1{t}"].to_numpy()
                            n0, n1 = g[f"net0{t}"].to_numpy(), g[f"net1{t}"].to_numpy()
                            r = dict(period=name, lam=lam, hold_min=H, trigger=trig, threshold=tau, version=ver,
                                     cases10=len(g), days=len(uniq), flagged=int(F.sum()),
                                     flagged_share=F.mean(), flagged_per_day=F.sum() / len(uniq))
                            m = {
                                "realized_rate": ratio(f * g.bunched, f),
                                "sim_rate_no_hold": ratio(f * b0, f),
                                "sim_rate_hold": ratio(f * b1, f),
                                "held_bus_change": ratio(f * (b1 - b0), f),
                                "held_bus_rel_change": ratio(f * (b1 - b0), f * b0),
                                "share_of_all_10min_bunching_removed": ratio(f * (b0 - b1), b0),
                                "net_change_per_hold": ratio(f * (n1 - n0), f),
                                "net_kept_share": ratio(f * (n0 - n1), f * (b0 - b1)),
                                # added after the first summary: outcome 2 as a share, like outcome 1's
                                "net_share_of_all_10min_bunching_removed": ratio(f * (n0 - n1), b0),
                                "behind_share": ratio(fb, f),
                                "behind_rate_no_hold": ratio(fb * g[f"beh_bun0{t}"], fb),
                                "behind_rate_hold": ratio(fb * g[f"beh_bun1{t}"], fb),
                                "behind_change": ratio(fb * (g[f"beh_bun1{t}"] - g[f"beh_bun0{t}"]), fb),
                                "behind_gap_no_hold_min": ratio(fb * g.beh_h0, fb),
                                "behind_gap_change_min": ratio(fb * (g.beh_h1 - g.beh_h0), fb),
                                "gap_ahead_change_min": ratio(f * (g.h_case1 - g.h_case0), f),
                                "delay_target_min": ratio(f * g.dT_target, f),
                                "delay_end_min": ratio(f * g.dT_end, f),
                                "held_member_share": ratio(f * g.held_share, f),
                                "hold_after_issue_min": ratio(fh * g.t_hold, fh),
                                "stops_hold_to_target": ratio(fh * g.stops_to_target, fh),
                                "h_at_hold_flagged_min": ratio(fh * hh, fh),
                                "h_at_hold_all_min": ratio(held * hh, held.astype(float)),
                                "load_ratio_flagged_vs_all": ratio(fh * hh, fh, held * hh, held.astype(float)),
                                "wait_no_hold_min": ratio(fw * g.wait0, fw),
                                "wait_hold_min": ratio(fw * g.wait1, fw),
                                "wait_change_min": ratio(fw * (g.wait1 - g.wait0), fw),
                            }
                            for k, (pt, lo, hi) in m.items():
                                r[k], r[f"{k}_lo"], r[f"{k}_hi"] = pt, lo, hi
                            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(RES / "holding_summary.csv", index=False)
    log(f"wrote results/holding_summary.csv ({len(res)} rows)")
    show(res)
    return res


def show(res):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    fmt = lambda r, k, s=100, d=1: f"{s * r[k]:.{d}f} [{s * r[k + '_lo']:.{d}f}, {s * r[k + '_hi']:.{d}f}]"  # noqa: E731
    for period in ("live", "test"):
        for lam in sorted(res.lam.unique(), reverse=True):
            for ver in ("raw", "dressed"):
                q = res[(res.period == period) & (res.lam == lam) & (res.version == ver)]
                print(f"\n{period}, lam {lam:g}, {ver}")
                out = pd.DataFrame({
                    "hold": q.hold_min, "trigger": q.trigger, "tau": q.threshold, "flagged": q.flagged,
                    "real%": (100 * q.realized_rate).round(1),
                    "sim no hold%": (100 * q.sim_rate_no_hold).round(1),
                    "sim hold%": (100 * q.sim_rate_hold).round(1),
                    "held-bus change pp": [fmt(r, "held_bus_change") for _, r in q.iterrows()],
                    "net pp": [fmt(r, "net_change_per_hold") for _, r in q.iterrows()],
                    "of all 10-min %": [fmt(r, "share_of_all_10min_bunching_removed") for _, r in q.iterrows()],
                    "behind pp": [fmt(r, "behind_change") for _, r in q.iterrows()],
                    "gap behind min": [fmt(r, "behind_gap_change_min", 1, 2) for _, r in q.iterrows()],
                    "delay min": [fmt(r, "delay_target_min", 1, 2) for _, r in q.iterrows()],
                    "load": q.load_ratio_flagged_vs_all.round(2),
                })
                print(out.to_string(index=False))


if __name__ == "__main__":
    {"check": check, "run": run, "summarize": summarize, "swaps": swaps}[sys.argv[1]]()
