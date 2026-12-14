"""
Corridor figures for the paper. One blue ramp: light = buses rarely bunch, dark = bunching-prone.

    python -m analysis.outputs.corridor_figures          both figures below
    python -m analysis.outputs.corridor_figures strips   the strips only
    python -m analysis.outputs.corridor_figures map      the map only

    figures/paper/corridor_strips.png  the route as a line, one strip per time of day and direction,
                                     6.5 in wide, in fixed 5% steps from 0 to 30%+
    figures/paper/route_map.png      the route on a street map, 6.5 in wide, weekday 3-7 pm;
                                     ribbons by direction, Halsted eastbound ringed in red. Uses only
                                     cached map tiles in data/tiles (no tile requests); map tiles
                                     (c) OpenStreetMap contributors.

Bunching here is the share of weekday arrivals in the 5-minute archive that came less than
2 minutes behind the bus ahead ([event] bunch_min).
"""

import io
import math
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize, to_rgba
import numpy as np
import pandas as pd
from PIL import Image

FIG = path("figures_paper")
FIG.mkdir(parents=True, exist_ok=True)
BIN = 0.25  # miles: the strips' resolution along 79th Street
LANDMARKS = ["Cicero", "Pulaski", "Kedzie", "Western", "Ashland", "Halsted",
             "Red Line", "Cottage Grove", "Stony Island", "Jeffery", "Lakefront"]
D = path("data") / "derived"
INK, INK2, SURF, NODATA = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
RED = "#c60c30"  # the one accent: marks the busiest place and time (CTA Red Line red)

# Sequential blue, validated reference ramp (steps 150-700).
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
LEVELS = [0, .05, .10, .15, .20, .25, .30, 1.0]
CMAP = ListedColormap(RAMP)
NORM = BoundaryNorm(LEVELS, CMAP.N)
SLIDE_MARKS = ["Cicero", "Pulaski", "Western", "Ashland", "Halsted", "Red Line",
               "Cottage Grove", "Stony Island"]

plt.rcParams.update({"font.family": "Arial", "font.size": 12, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "axes.edgecolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.labelcolor": INK})
plt.rcParams.update({"font.family": "Arial", "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK})


# ------------------------------------------------------------------ slide strips

# Hours a-b are whole clock hours, inclusive: 15-18 keeps 15:00-18:59, so the label says 3-7 pm.
PERIODS = [("AM rush", "7-10 am", 7, 9), ("Midday", "10 am-3 pm", 10, 14),
           ("PM rush", "3-7 pm", 15, 18), ("Evening", "7-11 pm", 19, 22)]


HIGHLIGHT = True


def strips(h, marks, east_end):
    """Bunching share by position along the route, one strip per period and direction, drawn at
    6.5 in wide. No title, subtitle or source line: those belong in the paper's caption."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    fig.subplots_adjust(left=0.15, right=0.95, top=0.97, bottom=0.20)
    gap, half = 1.5, 0.36
    for i, (label, hours, a, b) in enumerate(PERIODS):
        base = -i * gap
        p = h[h.hour.between(a, b)]
        for direction, y in [("East", base + half / 2 + 0.03), ("West", base - half / 2 - 0.03)]:
            g = p[p.direction == direction].groupby("mile").bunched.agg(["mean", "size"])
            g = g[g["size"] >= 80]
            for mile, r in g.iterrows():
                ax.add_patch(plt.Rectangle((mile - BIN / 2, y - half / 2), BIN, half,
                                           color=CMAP(NORM(r["mean"])), lw=0))
            ax.text(-0.2, y, "→" if direction == "East" else "←", ha="right", va="center",
                    fontsize=9, color=INK2)
        if label == "PM rush" and HIGHLIGHT:
            # Outline the 3-7 pm eastbound bin at Halsted, the busiest place and time on the route.
            hx = marks["Halsted"]
            pe = p[p.direction == "East"].groupby("mile").bunched.mean()
            hb = pe.index[np.argmin(np.abs(pe.index.values - hx))]
            y = base + half / 2 + 0.03
            ax.add_patch(plt.Rectangle((hb - BIN / 2, y - half / 2), BIN, half, fill=False,
                                       edgecolor=RED, lw=1.6, zorder=5))
            print(f"strips: outlined mile {hb:.2f} (Halsted at {hx:.2f}), PM rush eastbound {pe[hb]:.1%};"
                  f" row max {pe.max():.1%} at mile {pe.idxmax():.2f}")
        ax.text(-0.75, base + 0.12, label, ha="right", va="center", fontsize=9.5, color=INK)
        ax.text(-0.75, base - 0.30, hours, ha="right", va="center", fontsize=8, color=INK2)
    top = 0.75
    for name in SLIDE_MARKS:
        x = marks[name]
        ax.plot([x, x], [-(len(PERIODS) - 1) * gap - 0.55, top - 0.2], color=INK2, lw=0.8, ls=":",
                alpha=0.5, zorder=0)
        ax.text(x, top, name, rotation=35, ha="left", va="bottom", fontsize=7.5, color=INK2)
    ax.text(east_end, top, "Lake", rotation=35, ha="left", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xlim(-0.3, east_end + 0.3)
    ax.set_ylim(-(len(PERIODS) - 1) * gap - 0.7, top + 1.6)
    ax.axis("off")
    cax = fig.add_axes([0.36, 0.07, 0.55, 0.035])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, orientation="horizontal")
    cb.set_ticks([0.025 + 0.05 * i for i in range(6)] + [0.65])
    cb.set_ticklabels(["0-5%", "5-10%", "10-15%", "15-20%", "20-25%", "25-30%", "30%+"])
    cb.ax.tick_params(labelsize=7.5, length=0)
    cb.outline.set_visible(False)
    fig.text(0.35, 0.088, "Buses arriving < 2 min\nbehind the bus ahead", ha="right", va="center",
             fontsize=7.5, color=INK2)
    fig.text(0.02, 0.088, "→ eastbound\n← westbound", ha="left", va="center", fontsize=7.5, color=INK2)
    fig.savefig(FIG / "corridor_strips.png", dpi=300, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ slide map

TILE = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
CACHE = path("data") / "tiles"


def lonlat_to_px(lon, lat, z):
    n = 2 ** z * 256
    x = (lon + 180) / 360 * n
    y = (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def basemap(lon0, lat0, lon1, lat1, z, offline=False):
    x0, y1 = lonlat_to_px(lon0, lat0, z)
    x1, y0 = lonlat_to_px(lon1, lat1, z)
    tx0, tx1, ty0, ty1 = int(x0 // 256), int(x1 // 256), int(y0 // 256), int(y1 // 256)
    img = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    CACHE.mkdir(parents=True, exist_ok=True)
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            f = CACHE / f"{z}_{tx}_{ty}.png"
            if not f.exists():
                if offline:
                    raise FileNotFoundError(f"tile {f.name} is not cached; offline mode makes no tile requests")
                req = urllib.request.Request(TILE.format(z=z, x=tx, y=ty),
                                             headers={"User-Agent": "ece5694-project2/1.0 (course project)"})
                f.write_bytes(urllib.request.urlopen(req, timeout=60).read())
                time.sleep(0.2)
            img.paste(Image.open(f).convert("RGB"), ((tx - tx0) * 256, (ty - ty0) * 256))
    # Quiet the basemap so the data line carries the color.
    gray = img.convert("L").convert("RGB")
    img = Image.blend(gray, Image.new("RGB", gray.size, (252, 252, 251)), 0.55)
    crop = (int(x0 - tx0 * 256), int(y0 - ty0 * 256), int(x1 - tx0 * 256), int(y1 - ty0 * 256))
    return img.crop(crop), (x0, y0)


# Slide 2 map: a continuous version of the sequential blue (dataviz palette.md steps 150-700), so a
# ribbon's color is exact at each stop and blends to the next.
SEQ = ["#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
       "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
SEQ_NORM = Normalize(0, 0.30, clip=True)
STREETS = [("Pulaski", -87.7214), ("Western", -87.6826), ("Ashland", -87.6634), ("Halsted", -87.6443),
           ("Red Line", -87.6250), ("Cottage Grove", -87.6052), ("Stony Island", -87.5862)]
LABEL_BOX = dict(boxstyle="round,pad=0.15", fc=SURF, ec="none", alpha=0.85)


def ribbon_width(v):
    """Ribbon width in map pixels: 2 px with no bunching, 19 px at 30%, capped a little past that."""
    return 2.0 + 17.0 * np.clip(np.nan_to_num(v) / 0.30, 0, 1.1)


def route_map(h_all, report=False):
    """Slide 2: the PM-rush bunching rate on a street map cropped to the 79th Street band, at
    full slide width. Each direction is a ribbon on its own side of the street whose width and
    color both grow with the rate: exact at each stop, blended to the next. The stop with the
    highest rate is ringed in red (labeled on the slide version), and a wedge keys width and color. No
    title or credit line: the slide has its own, and its caption carries the credits."""
    import glob, zipfile
    z = zipfile.ZipFile(sorted(glob.glob(str(path("data") / "gtfs/cta_gtfs_*.zip")))[-1])
    stops = pd.read_csv(z.open("stops.txt"), dtype=str)[["stop_id", "stop_lat", "stop_lon"]]
    sp = pd.read_csv(D / "stop_pdist_79.csv", dtype={"pid": str, "stpid": str})
    pm = h_all[h_all.hour.between(15, 18)]
    rates = pm.groupby(["direction", "stpid"]).bunched.agg(["mean", "size"]).reset_index()

    lon0, lat0, lon1, lat1 = -87.775, 41.733, -87.515, 41.772
    zoom = 13
    img, (ox, oy) = basemap(lon0, lat0, lon1, lat1, zoom, offline=report)
    # Report mode: the same map at the 6.5 in text width. Map-pixel geometry (ribbons, leader lines,
    # label offsets in map px) scales with the map; type and point-sized marks are set for print.
    fs, fs2, fsl = (8, 7.5, 7.5) if report else (13, 12, 13)          # labels, lake label, legend
    dot, ring, edge, lead_lw = (1.2, 4.6, 0.2, 0.55) if report else (1.9, 7.0, 0.35, 0.8)
    img = Image.blend(img, Image.new("RGB", img.size, (252, 252, 251)), 0.35)  # quieter streets
    W, H = img.size
    fw = 6.5 if report else 13.333
    mh = fw * H / W                     # map height at full slide width
    lh = 0.40 if report else 0.62       # legend band under the map
    th = mh + lh
    fig = plt.figure(figsize=(fw, th))
    ax = fig.add_axes([0, lh / th, 1, mh / th])
    ax.imshow(img, extent=(0, W, H, 0))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    def px(lon, lat):
        x, y = lonlat_to_px(lon, lat, zoom)
        return x - ox, y - oy

    def color(v):
        return to_rgba(NODATA) if np.isnan(v) else SEQ_CMAP(SEQ_NORM(v))

    peak = None
    for pid, direction in [("1612", "East"), ("1599", "West")]:
        s = sp[sp.pid == pid].merge(stops, left_on="stpid", right_on="stop_id").sort_values("stop_pdist")
        s = s.merge(rates[rates.direction == direction][["stpid", "mean", "size"]], on="stpid", how="left")
        # The off-street Western terminal mixes buses ending there with buses passing through
        # (westbound: 24.6% at Oakley, 15.1% there, 20.4% at Western), which notches the ribbon.
        s = s[s.stpid != "15685"].reset_index(drop=True)
        xy = np.array([px(float(a), float(b)) for a, b in zip(s.stop_lon, s.stop_lat)])
        # stop_pdist_79.csv has some westbound stops out of street order (Dorchester, Kimbark and
        # Woodlawn share one distance; Springfield comes after Pulaski; checked against the buses'
        # own pings, Dec 8), which folds the ribbon. Along 79th Street, draw stops in street order
        # and take a 3-stop running median of y, so curbside offsets don't kink it. The Ford City
        # loop keeps its real shape.
        on = s.stop_name.str.startswith("79th Street").values
        i0, i1 = np.where(on)[0][[0, -1]]
        run = i0 + np.argsort(xy[i0:i1 + 1, 0] * (1 if direction == "East" else -1), kind="stable")
        order = np.r_[np.arange(i0), run, np.arange(i1 + 1, len(s))]
        s, xy = s.iloc[order].reset_index(drop=True), xy[order]
        y = xy[i0:i1 + 1, 1].copy()
        xy[i0 + 1:i1, 1] = np.median(np.stack([y[:-2], y[1:-1], y[2:]]), axis=0)
        d = np.gradient(xy, axis=0)
        nrm = np.stack([-d[:, 1], d[:, 0]], 1)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        v = np.where(s["size"].fillna(0).values >= 200, s["mean"].values, np.nan).astype(float)
        # Points every ~1.2 map px between stops, with the rate and the normal blended linearly.
        P, V, N = [], [], []
        for i in range(len(xy) - 1):
            n = max(2, int(np.hypot(*(xy[i + 1] - xy[i])) / 1.2))
            t = np.linspace(0, 1, n, endpoint=False)[:, None]
            P.append(xy[i] + t * (xy[i + 1] - xy[i]))
            V.append(v[i] + t[:, 0] * (v[i + 1] - v[i]))
            nn = nrm[i] + t * (nrm[i + 1] - nrm[i])
            N.append(nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9))
        P, V, N = np.vstack(P + [xy[-1:]]), np.concatenate(V + [v[-1:]]), np.vstack(N + [nrm[-1:]])
        # Moving along -nrm puts eastbound on the north side and westbound on the south side.
        inner = P - 3.0 * N
        outer = inner - ribbon_width(V)[:, None] * N
        quads = [[inner[j], inner[j + 1], outer[j + 1], outer[j]] for j in range(len(P) - 1)]
        cols = [color(x) for x in (V[:-1] + V[1:]) / 2]
        ax.add_collection(PolyCollection(quads, facecolors=cols, edgecolors=cols, linewidths=edge, zorder=3))
        ok = ~np.isnan(v)
        st = xy - 3.0 * nrm                 # each stop: a small dot on the ribbon's street-side edge
        ax.scatter(st[ok, 0], st[ok, 1], s=dot ** 2, c=INK2, linewidths=0, zorder=5)
        i = np.where(ok)[0][np.argmax(v[ok])]
        if peak is None or v[i] > peak[0]:
            peak = (v[i], direction, s.stop_name.iloc[i])
        if direction == "East":
            j = int(np.where(s.stpid.values == "2762")[0][0])          # 79th Street & Halsted
            halsted = (v[j], xy[j], nrm[j])
        # Direction labels near the lake end, each on its ribbon's outer side.
        k = int(len(xy) * 0.93) if direction == "East" else int(len(xy) * 0.07)
        if report and direction == "East":
            # At print size "Stony Island" and "eastbound" would run together at the lake end, so the
            # eastbound label sits in the open space above the street between Pulaski and Ashland.
            k = int(np.argmin(np.abs(xy[:, 0] - px(-87.692, 41.7509)[0])))
        tx, ty = xy[k] - 22.0 * nrm[k]
        ax.annotate("eastbound →" if direction == "East" else "← westbound", (tx, ty),
                    xytext=(0, (7 if report else 14) * (1 if direction == "East" else -1)), textcoords="offset points",
                    ha="center", va="bottom" if direction == "East" else "top", fontsize=fs, color=INK, zorder=6,
                    bbox=LABEL_BOX)

    # Cross streets alternate above and below the ribbons so neighbors never collide.
    for k, (name, lon) in enumerate(STREETS):
        x, y = px(lon, 41.7509)
        above = k % 2 == 0
        a, b = (y - 27, y - 41) if above else (y + 27, y + 41)
        ax.plot([x, x], [a, b], color=INK2, lw=lead_lw, zorder=4)
        ax.text(x, b - 2 if above else b + 2, name, ha="center", va="bottom" if above else "top",
                fontsize=fs, color=INK, zorder=6, bbox=LABEL_BOX)
    x, y = px(-87.7445, 41.7535)
    ax.text(x - 14, y, "Ford City\n(west end)", ha="right", va="center", fontsize=fs, color=INK, zorder=6,
            bbox=LABEL_BOX)
    x, y = px(-87.5449, 41.7519)
    ax.text(x + 16, y, "Lake\n(east end)", ha="left", va="center", fontsize=fs2, color=INK2, zorder=6)

    # Call out the highest stretch at its landmark stop: a ring on the ribbon and a label above the
    # cross-street labels. The single highest stop is Peoria (30.22%), but Halsted next door
    # (30.20%) is tied within noise (one standard error is about 0.6 points; Aberdeen to Normal
    # are all 29.6-30.2%), is a street the audience knows, and is one of the forecast stops.
    # The assert keeps the label true if the data change.
    v, sxy, n = halsted
    assert peak[0] - v < 0.005, (peak, v)
    direction = "East"
    w = ribbon_width(v)
    cx, cy = sxy - (3.0 + w / 2) * n                        # middle of the ribbon at that stop
    ax.scatter([cx], [cy], s=ring ** 2, c="white", edgecolors=RED if report else INK,
               linewidths=1.3 if report else 1.1, zorder=7)
    if report:
        # Paper version: no callout text; the caption names the ringed stop (Halsted eastbound).
        print(f"route map: ring at Halsted eastbound, {v:.1%} (highest stop {peak[2]}, {peak[0]:.1%})")
    if not report:
        up = direction == "East"                                # eastbound ribbon is the upper one
        ey = (sxy - (3.0 + w + 2.0) * n)[1]                     # just past the ribbon's outer edge
        ly = sxy[1] + (-92 if up else 92)                       # well clear of the cross-street labels
        ax.plot([cx, cx], [ey, ly], color=INK2, lw=lead_lw, zorder=6)
        label = f"Highest: around Halsted, eastbound, {v:.0%}"
        ax.text(cx, ly + (-2 if up else 2), label,
                ha="center", va="bottom" if up else "top", fontsize=fs + (0.5 if report else 0), color=INK, zorder=7,
                bbox=LABEL_BOX)

    # Legend: a wedge whose height is the ribbon width at each rate (to scale) and whose color is
    # the ribbon color, so one key explains both.
    lax = fig.add_axes([0, 0, 1, lh / th])
    lax.set_xlim(0, fw)
    lax.set_ylim(0, lh)
    lax.axis("off")
    x0, x1, base = (0.40 * fw, 0.88 * fw, 0.20) if report else (0.34 * fw, 0.86 * fw, 0.30)
    vv = np.linspace(0, 0.30, 241)
    xx = x0 + (x1 - x0) * vv / 0.30
    hh = ribbon_width(vv) * fw / W                          # map px to inches
    wedge = [[(xx[j], base), (xx[j + 1], base), (xx[j + 1], base + hh[j + 1]), (xx[j], base + hh[j])]
             for j in range(len(vv) - 1)]
    wc = [SEQ_CMAP(SEQ_NORM((vv[j] + vv[j + 1]) / 2)) for j in range(len(vv) - 1)]
    lax.add_collection(PolyCollection(wedge, facecolors=wc, edgecolors=wc, linewidths=edge))
    for t, lab in [(0, "0%"), (0.1, "10%"), (0.2, "20%"), (0.3, "30%+")]:
        lax.text(x0 + (x1 - x0) * t / 0.30, base - (0.025 if report else 0.04), lab, ha="center", va="top",
                 fontsize=fsl, color=INK)
    lax.text(x0 - (0.08 if report else 0.13), base + (0.04 if report else 0.075),
             "Buses arriving < 2 min behind the bus ahead", ha="right", va="center", fontsize=fsl, color=INK2)
    out = FIG / "route_map.png" if report else path("figures_diagnostics") / "slide_route_map.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300 if report else 200, facecolor="white" if report else SURF)
    plt.close(fig)
    print(f"wrote {out.name}: {fw} x {th:.2f} in; ring at Halsted "
          f"(Halsted {v:.2%}; highest stop {peak[2]}, {peak[1]}, {peak[0]:.2%})")


def load_corridor():
    """Weekday headways on 79th Street itself, binned every BIN miles east of Cicero, plus landmark positions."""
    z = zipfile.ZipFile(path("gtfs_current"))
    stops = pd.read_csv(z.open("stops.txt"), dtype=str)[["stop_id", "stop_name", "stop_lon", "stop_lat"]]
    h = pd.read_parquet(D / "headways_archive_79.parquet",
                        columns=["stpid", "direction", "headway_valid", "bunched", "arr_local", "vid"])
    h = h[h.headway_valid & (h.arr_local.dt.dayofweek < 5)]
    h = h.merge(stops, left_on="stpid", right_on="stop_id")
    # Keep the 79th St corridor itself (the Ford City loop runs north on Cicero).
    h = h[h.stop_lat.astype(float).between(41.746, 41.754)]
    lon = h.stop_lon.astype(float)
    west = lon.min()
    k = 364_000 * np.cos(np.radians(41.75)) / 5280   # miles per degree of longitude at 41.75 N
    h["mile"] = ((lon - west) * k / BIN).round() * BIN
    h["hour"] = h.arr_local.dt.hour
    marks = {}
    for name in LANDMARKS:
        m = stops[stops.stop_name.str.contains(name if name != "Red Line" else "79th Red Line")
                  & stops.stop_name.str.contains("79th")]
        if len(m):
            marks[name] = (m.stop_lon.astype(float).mean() - west) * k
    return h, marks


def load_all():
    """Headways with hour, for the map (all stops including the Ford City loop)."""
    h = pd.read_parquet(D / "headways_archive_79.parquet",
                        columns=["stpid", "direction", "headway_valid", "bunched", "arr_local"])
    h = h[h.headway_valid & (h.arr_local.dt.dayofweek < 5)]
    h["hour"] = h.arr_local.dt.hour
    return h[["stpid", "direction", "bunched", "hour"]]


if __name__ == "__main__":
    which = sys.argv[1:] or ["strips", "map"]
    if "strips" in which:
        h, marks = load_corridor()
        strips(h, marks, float(h.mile.max()))
        del h
    if "map" in which:
        route_map(load_all(), report=True)
    print("done")
