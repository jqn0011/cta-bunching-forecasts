"""
The frozen model, applied to cases it never saw.

    python -m analysis.models.analogs.frozen check   # reproduce the Nov 2 tune forecasts exactly
    python -m analysis.models.analogs.frozen test    # score the test week (Oct 24-30), once
    python -m analysis.models.analogs.frozen live    # score the live period (needs live_cases.py output)

The model is what was pushed to GitHub on 2026-11-02 23:43 UTC (commit dacad4e):
settings in results/analogs_choice.json (weights 'state x2', K=100, m=50), the
library is the training cases, the scaling uses training means and SDs, and the
forecast is shrunk toward the trailing 4-week climatology. Nothing is re-chosen
here; the code calls the step-6 and step-8 functions and only generalizes them
from the tune split to any set of cases. `check` proves it: the tune forecasts
it recomputes must equal the frozen ones.

Intervals: 95% whole-day bootstrap, plus Bonferroni-widened ones (4 lead times
tested at once, so 98.75%), as the professor asked for multiple comparisons.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401
FC = path("forecasts")  # results/forecasts: the published forecasts
FC.mkdir(parents=True, exist_ok=True)


from analysis.models.analogs import analogs as A
from analysis.baselines import baselines as B

D, RES = path("data") / "derived", path("results")
CHOICE = json.loads((RES / "analogs_choice.json").read_text())
KEY = ["issue_utc", "vid", "stpid", "lead"]
CASE_COLS = ["split", "service_date", "issue_utc", "lead", "vid", "stpid", "hour", "daytype",
             "miles_from_start", "target_miles_from_start", "gap_ahead_ft", "gap_behind_ft",
             "buses_in_direction", "sched_headway_min", "vsby", "headway_min"]
MODELS = ["static", "seasonal", "trailing", "persist", "schedule", "analog"]
N_TESTS = CFG["scoring"]["n_tests"]  # lead times compared at once


# ------------------------------------------------------------------ model

def features(c, emb, sched_fill):
    """analogs.load()'s feature code for any cases. The only difference: the
    missing-schedule fill is the frozen value (median over train + tune)."""
    c = c.copy()
    c["bunched"] = c.headway_min < B.BUNCH_MIN
    c["vid_num"] = pd.to_numeric(c.vid, errors="coerce").fillna(-1).astype("int32")
    c = pd.merge_asof(c.sort_values("issue_utc"), emb.rename(columns={"vid": "vid_num"}),
                      left_on="issue_utc", right_on="known_utc", by="vid_num",
                      tolerance=pd.Timedelta("30min")).drop(columns=["known_utc", "vid_num"])
    sched = c.sched_headway_min.fillna(sched_fill)
    f = pd.DataFrame(index=c.index)
    f["miles"] = c.miles_from_start
    f["target_miles"] = c.target_miles_from_start
    f["gap_ahead_mi"] = (c.gap_ahead_ft / 5280).clip(0, 3).fillna(3)
    f["gap_behind_mi"] = (c.gap_behind_ft / 5280).clip(0, 3).fillna(3)
    for k in ("h0", "h1", "h2"):
        f[k] = c[k].clip(0, 20).fillna(sched)
    f["h_trend"] = f.h0 - f.h2
    f["hour_sin"] = np.sin(2 * np.pi * c.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * c.hour / 24)
    f["sat"] = (c.daytype == "sat").astype(float)
    f["sun"] = (c.daytype == "sun").astype(float)
    f["sched_h"] = sched.clip(0, 30)
    f["buses"] = c.buses_in_direction
    f["vsby"] = c.vsby.clip(0, 10).fillna(10)
    return c, f.astype("float32")


def library():
    """Train + tune cases and features, exactly as step 8 built them."""
    c, f = A.load()
    return c, f, float(c.sched_headway_min.median())


def analog(c_lib, f_lib, c_new, f_new, trailing, thresholds=(B.BUNCH_MIN,)):
    """Frozen analog forecasts for new cases. trailing: {threshold: array aligned with c_new}.
    Neighbors are queried 400 deep and cut to K, as step 8 did, so ties break the same way."""
    w, K, m = A.WEIGHTS[CHOICE["weights"]], int(CHOICE["K"]), float(CHOICE["m"])
    n_lib = len(f_lib)
    f_all = pd.concat([f_lib, f_new], ignore_index=True)
    train = np.r_[(c_lib.split == "train").to_numpy(), np.zeros(len(f_new), bool)]
    z = A.scaled(f_all, train, w)
    del f_all
    h_lib = c_lib.headway_min.to_numpy()
    out = {th: np.full(len(c_new), np.nan) for th in thresholds}
    for lead in sorted(c_new.lead.unique()):
        tr = np.where(train[:n_lib] & (c_lib.lead == lead).to_numpy())[0]
        q = np.where((c_new.lead == lead).to_numpy())[0]
        nn = NearestNeighbors(n_neighbors=A.K_MAX, algorithm="kd_tree", n_jobs=4).fit(z[tr])
        _, ind = nn.kneighbors(z[n_lib + q])
        ind = ind[:, :K]
        for th in thresholds:
            k = (h_lib[tr] < th).astype(np.int8)[ind].sum(1)
            out[th][q] = (k + m * trailing[th][q]) / (K + m)
        print(f"  analog lead {lead}: {len(q):,} cases", flush=True)
    return {th: np.clip(p, B.P_MIN, B.P_MAX) for th, p in out.items()}


def baselines_for(new, cases, daily, threshold=B.BUNCH_MIN):
    """Step-6 baselines (baselines.run) for any cases: fit on training cases only."""
    train = cases[cases.split == "train"].copy()
    new = new.copy().reset_index(drop=True)  # conditional() aligns its fallback on the index
    new["static"] = B.static(new, daily)
    new["seasonal"] = B.windowed(new, daily, B.seasonal_window)
    new["trailing"] = B.windowed(new, daily, B.trailing_window)
    for d in (train, new):
        d["state"] = B.state_column(d, threshold)
        d["sbin"] = B.sched_bin(d)
    new["persist"] = B.conditional(new, train, ["lead", "state"], "persist")
    new["schedule"] = B.conditional(new, train, ["lead", "sbin"], "schedule")
    return new


# ------------------------------------------------------------------ scoring

def evaluate(df, models, ref, reps=1000, label="bunched"):
    """baselines.evaluate plus Bonferroni-widened intervals (N_TESTS lead times)."""
    rng = np.random.default_rng(B.SEED)
    a = 100 * 0.05 / N_TESTS / 2
    rows = []
    for lead, g in df.groupby("lead"):
        y = g[label].to_numpy().astype(bool)
        uniq, inv = np.unique(g.service_date.to_numpy(), return_inverse=True)
        cnt = np.bincount(inv)
        per = {}
        for m in models:
            b, i = B.scores(g[m].to_numpy(), y)
            per[m] = (np.bincount(inv, b), np.bincount(inv, i))
        s = rng.integers(0, len(uniq), (reps, len(uniq)))
        rb, ri = per[ref]
        for m in models:
            bss = 1 - per[m][0][s].sum(1) / rb[s].sum(1)
            gain = (ri[s].sum(1) - per[m][1][s].sum(1)) / cnt[s].sum(1)
            rows.append(dict(
                lead=lead, model=m, ref=ref, cases=len(g), days=len(uniq), base_rate=y.mean(),
                brier=per[m][0].sum() / cnt.sum(), ign=per[m][1].sum() / cnt.sum(),
                brier_skill=1 - per[m][0].sum() / rb.sum(),
                bss_lo=np.percentile(bss, 2.5), bss_hi=np.percentile(bss, 97.5),
                bss_lo_bonf=np.percentile(bss, a), bss_hi_bonf=np.percentile(bss, 100 - a),
                ign_gain_bits=(ri.sum() - per[m][1].sum()) / cnt.sum(),
                gain_lo=np.percentile(gain, 2.5), gain_hi=np.percentile(gain, 97.5),
                gain_lo_bonf=np.percentile(gain, a), gain_hi_bonf=np.percentile(gain, 100 - a)))
    return pd.DataFrame(rows)


def conditional(df):
    """Analog vs trailing by situation (analogs.conditional, with Bonferroni bands)."""
    groups = {"already bunched (last headway < 2 min)": df.h0 < 2,
              "not bunched now": df.h0 >= 2,
              "near the start (< 3 mi)": df.miles_from_start < 3,
              "mid-route (3-7 mi)": df.miles_from_start.between(3, 7),
              "far (> 7 mi)": df.miles_from_start > 7}
    rows = [evaluate(df[mask], ["trailing", "analog"], ref="trailing").query("model == 'analog'")
            .assign(situation=name) for name, mask in groups.items()]
    return pd.concat(rows, ignore_index=True)


def show(res, title):
    cols = ["lead", "model", "cases", "brier_skill", "bss_lo", "bss_hi", "bss_lo_bonf", "bss_hi_bonf",
            "ign_gain_bits", "gain_lo", "gain_hi"]
    print(f"\n{title}")
    print(res[cols].round(4).to_string(index=False))


# ------------------------------------------------------------------ runs

def check():
    t0 = time.time()
    c_lib, f_lib, fill = library()
    print(f"library: {len(c_lib):,} train+tune cases ({time.time() - t0:.0f}s)", flush=True)
    tune_mask = (c_lib.split == "tune").to_numpy()
    c_t = c_lib[tune_mask].reset_index(drop=True)
    f_t = f_lib[tune_mask].reset_index(drop=True)
    base = pd.read_parquet(D / "baselines_tune.parquet", columns=KEY + ["trailing"])
    trail = c_t[KEY].merge(base, on=KEY, how="left").trailing.to_numpy()
    p = analog(c_lib, f_lib, c_t, f_t, {B.BUNCH_MIN: trail})[B.BUNCH_MIN]
    old = pd.read_parquet(D / "analogs_tune.parquet", columns=KEY + ["analog"])
    j = c_t[KEY].assign(new=p).merge(old, on=KEY, how="inner")
    d = (j.new - j.analog).abs()
    print(f"\nreproduced {len(j):,} of {len(old):,} frozen tune forecasts: max |diff| {d.max():.2e}, "
          f"identical to 1e-9: {(d < 1e-9).mean():.4%}, mean frozen {j.analog.mean():.5f} vs "
          f"recomputed {j.new.mean():.5f}  ({time.time() - t0:.0f}s)")
    (RES / "frozen_check.json").write_text(json.dumps(dict(
        reproduced=int(len(j)), frozen=int(len(old)), max_abs_diff=float(d.max()),
        share_identical=float((d < 1e-9).mean())), indent=2))


def test():
    t0 = time.time()
    c_lib, f_lib, fill = library()
    emb = A.embedding()
    raw = pd.read_parquet(D / "cases_79.parquet", columns=CASE_COLS)
    c_new, f_new = features(raw[raw.split == "test"].reset_index(drop=True), emb, fill)
    del raw, emb
    print(f"test week: {len(c_new):,} cases ({time.time() - t0:.0f}s)", flush=True)

    cases = {th: B.load_cases(th) for th in (1.5, 2.0, 2.5)}
    daily = {th: B.load_target_headways(th) for th in (1.5, 2.0, 2.5)}
    base = baselines_for(cases[2.0][cases[2.0].split == "test"], cases[2.0], daily[2.0])
    trail, stat = {}, {}
    for th in (1.5, 2.5):
        new = cases[th][cases[th].split == "test"]
        b = new[KEY].assign(trailing=B.windowed(new, daily[th], B.trailing_window),
                            static=B.static(new, daily[th]))
        b = c_new[KEY].merge(b, on=KEY, how="left")
        trail[th], stat[th] = b.trailing.to_numpy(), b.static.to_numpy()
    bm = c_new[KEY].merge(base[KEY + ["static", "seasonal", "trailing", "persist", "schedule"]],
                          on=KEY, how="left")
    trail[2.0] = bm.trailing.to_numpy()
    assert len(bm) == len(c_new) and all(len(v) == len(c_new) for v in trail.values()), "keys not unique"
    p = analog(c_lib, f_lib, c_new, f_new, trail, thresholds=(1.5, 2.0, 2.5))

    out = c_new[KEY + ["service_date", "bunched", "miles_from_start", "headway_min"]].copy()
    for col in ["static", "seasonal", "trailing", "persist", "schedule"]:
        out[col] = bm[col].to_numpy()
    out["analog"] = p[2.0]
    out["h0"] = f_new.h0.to_numpy()
    out["gap_ahead_mi"] = f_new.gap_ahead_mi.to_numpy()
    for th in (1.5, 2.5):
        tag = str(th).replace(".", "")
        out[f"analog_{tag}"], out[f"trailing_{tag}"], out[f"static_{tag}"] = p[th], trail[th], stat[th]
        out[f"bunched_{tag}"] = out.headway_min < th
    assert out[MODELS].notna().all().all(), out[MODELS].isna().sum()
    out.to_parquet(FC / "forecasts_test.parquet", index=False)

    res = pd.concat([evaluate(out, MODELS, ref="static"), evaluate(out, MODELS, ref="trailing")])
    res.to_csv(RES / "test_scores.csv", index=False)
    show(res[res.ref == "trailing"], "TEST WEEK (Oct 24-30), skill vs trailing climatology "
         "[95%] and [Bonferroni 98.75%] whole-day bootstrap:")
    show(res[(res.ref == "static") & res.model.isin(["trailing", "persist", "analog"])],
         "TEST WEEK, skill vs static climatology:")
    cond = conditional(out)
    cond.to_csv(RES / "test_conditional.csv", index=False)
    print("\nAnalog vs trailing by situation:")
    print(cond[["situation", "lead", "cases", "brier_skill", "bss_lo", "bss_hi", "bss_lo_bonf",
                "bss_hi_bonf"]].round(4).to_string(index=False))
    rows = []
    for th in (1.5, 2.0, 2.5):
        tag = "" if th == 2.0 else "_" + str(th).replace(".", "")
        d = out.rename(columns={f"analog{tag}": "a", f"trailing{tag}": "t", f"bunched{tag}": "y"})
        r = evaluate(d.assign(bunched=d.y), ["t", "a"], ref="t").query("model == 'a'")
        rows.append(r.assign(threshold_min=th, model="analog"))
    thr = pd.concat(rows, ignore_index=True)
    thr.to_csv(RES / "test_threshold.csv", index=False)
    print("\nThreshold sensitivity (analog vs trailing, Brier skill):")
    print(thr.pivot(index="lead", columns="threshold_min", values="brier_skill").round(4).to_string())
    print("\nBase rate by lead:", out.groupby("lead").bunched.mean().round(3).to_dict())
    stamp = pd.Timestamp.now(tz="America/Chicago").strftime("%Y-%m-%d %H:%M %Z")
    with open(RES / "scoring_log.txt", "a") as fh:
        fh.write(f"{stamp}  test week (Oct 24-30) scored with the frozen Nov 2 model: "
                 f"{len(out):,} cases\n")
    print(f"\ndone in {time.time() - t0:.0f}s")


def daily_thinned(threshold=B.BUNCH_MIN, since="2026-10-31"):
    """baselines.load_target_headways on the thinned logger, for days the archive lacks."""
    h = pd.read_parquet(D / "headways_thinned_79.parquet",
                        columns=["stpid", "arr_local", "headway_valid", "headway_min", "service_date"])
    h = h[h.headway_valid & h.stpid.isin(B.TARGETS)].copy()
    h["bunched"] = h.headway_min < threshold
    h["thour"] = h.arr_local.dt.hour
    dow = h.arr_local.dt.dayofweek
    h["daytype"] = np.select([dow == 6, dow == 5], ["sun", "sat"], "wkd")
    h["date"] = pd.to_datetime(h.service_date.astype(str))
    d = h.groupby(["stpid", "thour", "daytype", "date"]).bunched.agg(k="sum", n="size").reset_index()
    return d[d.date >= since]


def weekly_scores(lv):
    """Analog vs trailing, week by week. Weeks run Tue-Mon by service day, so the live period
    (Tue Nov 3 - Mon Dec 7) is exactly five weeks. Thanksgiving is Thu Nov 26. Fixed Dec 8:
    the live split starts at midnight Nov 3, so its first few hours belong to service day Nov 2
    and had formed a spurious partial week of their own; they now count with the first week."""
    first = lv.issue_utc.dt.tz_convert(B.TZ).dt.tz_localize(None).dt.normalize().min()
    day = pd.to_datetime(lv.service_date).clip(lower=first)
    wk = lv.assign(week=day.dt.to_period("W-MON").dt.start_time)
    return pd.concat([evaluate(g, ["trailing", "analog"], ref="trailing").query("model == 'analog'")
                      .assign(week=w.strftime("%Y-%m-%d"), days=g.service_date.nunique())
                      for w, g in wk.groupby("week")], ignore_index=True)


def live():
    """Score the frozen model on logger-built cases: the live period, and the test week
    rebuilt from the thinned logger (to check the thinned inputs match the archive's)."""
    t0 = time.time()
    c_lib, f_lib, fill = library()
    emb = pd.read_parquet(D / "embedding_thinned_79.parquet")
    raw = pd.read_parquet(D / "cases_live_79.parquet")
    print(f"logger cases: {raw.split.value_counts().to_dict()} ({time.time() - t0:.0f}s)", flush=True)
    c_new, f_new = features(raw[CASE_COLS + ["expected_min", "last_headway_min", "has_truth",
                                             "has_thinned", "headway_min_thinned"]], emb, fill)

    cases = B.load_cases(B.BUNCH_MIN)
    daily = pd.concat([B.load_target_headways(), daily_thinned()], ignore_index=True)
    new = c_new[["split", "service_date", "issue_utc", "lead", "expected_min", "vid", "stpid", "daytype",
                 "last_headway_min", "sched_headway_min", "headway_min"]].copy()
    new["target_local"] = (new.issue_utc + pd.to_timedelta(new.expected_min, unit="m")).dt.tz_convert(B.TZ)
    new["thour"] = new.target_local.dt.hour
    new["date"] = pd.to_datetime(new.service_date)
    new["bunched"] = new.headway_min < B.BUNCH_MIN
    base = baselines_for(new, cases, daily)
    del cases
    p = analog(c_lib, f_lib, c_new, f_new, {B.BUNCH_MIN: base.trailing.to_numpy()})[B.BUNCH_MIN]

    out = c_new[KEY + ["split", "service_date", "miles_from_start", "has_truth", "has_thinned",
                       "headway_min", "headway_min_thinned"]].copy()
    for col in ["static", "seasonal", "trailing", "persist", "schedule"]:
        out[col] = base[col].to_numpy()
    out["analog"] = p
    out["h0"] = f_new.h0.to_numpy()
    out["gap_ahead_mi"] = f_new.gap_ahead_mi.to_numpy()
    out["bunched"] = out.headway_min < B.BUNCH_MIN                 # 30-s logger truth
    out["bunched_thinned"] = out.headway_min_thinned < B.BUNCH_MIN  # archive-like truth
    assert out[MODELS].notna().all().all(), out[MODELS].isna().sum()
    out.to_parquet(FC / "forecasts_logger.parquet", index=False)

    lv = out[(out.split == "live") & out.has_truth]
    res = pd.concat([evaluate(lv, MODELS, ref="static"), evaluate(lv, MODELS, ref="trailing")])
    res.to_csv(RES / "live_scores.csv", index=False)
    show(res[res.ref == "trailing"], "LIVE (Nov 3 - Dec 7), 30-s truth, skill vs trailing climatology:")
    show(res[(res.ref == "static") & res.model.isin(["trailing", "persist", "analog"])],
         "LIVE, skill vs static climatology:")
    lt = out[(out.split == "live") & out.has_thinned]
    res_t = evaluate(lt.assign(bunched=lt.bunched_thinned), MODELS, ref="trailing")
    res_t.to_csv(RES / "live_scores_thinned_truth.csv", index=False)
    show(res_t[res_t.model.isin(["persist", "analog"])], "LIVE, archive-like truth (thinned):")
    cond = conditional(lv)
    cond.to_csv(RES / "live_conditional.csv", index=False)
    print("\nLIVE analog vs trailing by situation:")
    print(cond[["situation", "lead", "cases", "brier_skill", "bss_lo", "bss_hi"]].round(4).to_string(index=False))

    weekly = weekly_scores(lv)
    weekly.to_csv(RES / "live_weekly.csv", index=False)
    print("\nLIVE weekly Brier skill (analog vs trailing):")
    print(weekly.pivot(index="week", columns="lead", values="brier_skill").round(4).to_string())

    # The test week twice: archive inputs (frozen cases) vs thinned-logger inputs.
    tl = out[(out.split == "test_logger")]
    ta = pd.read_parquet(FC / "forecasts_test.parquet")
    j = ta.merge(tl, on=KEY, suffixes=("_arch", "_log"))
    print(f"\nTEST WEEK BOTH WAYS: {len(ta):,} archive-built cases, {len(tl):,} logger-built, "
          f"{len(j):,} in both")
    print(f"  same last headway (within 0.5 min): {((j.h0_arch - j.h0_log).abs() < .5).mean():.1%}; "
          f"gap ahead within 0.1 mi: {((j.gap_ahead_mi_arch - j.gap_ahead_mi_log).abs() < .1).mean():.1%}")
    jt = j[j.has_thinned]
    print(f"  label agreement, archive vs thinned truth: {(jt.bunched_arch == jt.bunched_thinned).mean():.1%}; "
          f"archive bunched {jt.bunched_arch.mean():.3f}, thinned {jt.bunched_thinned.mean():.3f}")
    jl = j[j.has_truth]
    print(f"  archive vs 30-s truth: {(jl.bunched_arch == jl.bunched_log).mean():.1%} agree; "
          f"30-s bunched {jl.bunched_log.mean():.3f}; forecast corr analog "
          f"{np.corrcoef(j.analog_arch, j.analog_log)[0, 1]:.3f}")
    both = []
    for name, d, label in [("archive inputs, archive truth", ta, "bunched"),
                           ("thinned inputs, thinned truth", tl[tl.has_thinned], "bunched_thinned"),
                           ("thinned inputs, 30-s truth", tl[tl.has_truth], "bunched")]:
        r = evaluate(d.assign(bunched=d[label]), ["trailing", "analog"], ref="trailing")
        both.append(r.query("model == 'analog'").assign(version=name))
    both = pd.concat(both, ignore_index=True)
    both.to_csv(RES / "test_both_ways.csv", index=False)
    print(both.pivot(index="version", columns="lead", values="brier_skill").round(4).to_string())
    stamp = pd.Timestamp.now(tz="America/Chicago").strftime("%Y-%m-%d %H:%M %Z")
    with open(RES / "scoring_log.txt", "a") as fh:
        fh.write(f"{stamp}  live period (Nov 3 - Dec 7) scored with the frozen Nov 2 model: "
                 f"{len(lv):,} cases with 30-s truth\n")
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    {"check": check, "test": test, "live": live}[sys.argv[1]]()
