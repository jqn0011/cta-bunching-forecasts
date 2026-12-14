"""
Network map: every CTA bus and 'L' route in gray, route 79 picked out (a locator for the paper).

    python -m analysis.outputs.cover_map          -> figures/diagnostics/cover_network.png
    python -m analysis.outputs.cover_map report   -> figures/paper/network_locator.png: a locator for the report, drawn at
                                    its printed size (about 2.1 x 2.9 in) with 7.5-9 pt labels, on white

Reads the frozen Oct 26 GTFS (data/gtfs/cta_gtfs_2026-10-26.zip). For each route it draws
the two most-used shapes, so short-turn and deadhead variants don't clutter the map.
The figure is drawn at its printed size (PANEL_H inches tall), so line widths are true to size.
GTFS data provided by Chicago Transit Authority.
"""
import math
import sys
import zipfile
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401


sys.dont_write_bytecode = True

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe

GTFS = path("gtfs_current")
OUT = path("figures_diagnostics") / "cover_network.png"

PANEL_H = 5.65                                  # inches; must match the cover's panel height
LAT0, LAT1, LON0, LON1 = 41.64, 41.985, -87.855, -87.52   # city, south of Devon
ACCENT, INK2, PAPER = "#1F3A5F", "#52514E", "#FCFCFB"
BUS, RAIL = "#C3C8CE", "#8C9196"


def shapes():
    zf = zipfile.ZipFile(GTFS)
    routes = pd.read_csv(zf.open("routes.txt"), dtype=str)
    rtype = dict(zip(routes.route_id, routes.route_type))
    trips = pd.read_csv(zf.open("trips.txt"), dtype=str, usecols=["route_id", "shape_id"])
    top = (trips.groupby(["route_id", "shape_id"]).size().reset_index(name="n")
           .sort_values("n", ascending=False).groupby("route_id").head(2))
    keep = dict(zip(top.shape_id, top.route_id))
    parts = []
    for ch in pd.read_csv(zf.open("shapes.txt"), dtype={"shape_id": str}, chunksize=400_000,
                          usecols=["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"]):
        parts.append(ch[ch.shape_id.isin(keep)])
    sh = pd.concat(parts).sort_values(["shape_id", "shape_pt_sequence"])
    sh["route_id"] = sh.shape_id.map(keep)
    sh["type"] = sh.route_id.map(rtype)
    return sh


def main(report=False):
    plt.rcParams["font.family"] = "Arial"
    # Report: drawn at the size it prints, so line widths and type are true to size there too.
    panel_h, out, dpi = (2.9, path("figures_paper") / "network_locator.png", 300) if report else (PANEL_H, OUT, 220)
    bus_lw, rail_lw, r79_lw, halo = (0.4, 0.8, 2.2, 4.0) if report else (0.75, 1.5, 4.2, 8)
    fs79, fslake, fsloop = (9, 8, 7.5) if report else (15, 13, 10.5)
    sh = shapes()
    k = math.cos(math.radians((LAT0 + LAT1) / 2))
    w_in = panel_h * (LON1 - LON0) * k / (LAT1 - LAT0)
    fig = plt.figure(figsize=(w_in, panel_h), dpi=dpi)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.patch.set_alpha(0)
    ax.set_xlim(LON0, LON1)
    ax.set_ylim(LAT0, LAT1)
    ax.set_aspect(1 / k)
    ax.axis("off")
    for (sid, typ, rid), g in sh.groupby(["shape_id", "type", "route_id"]):
        if rid == "79":
            continue
        rail = typ == "1"
        ax.plot(g.shape_pt_lon, g.shape_pt_lat, color=RAIL if rail else BUS, lw=rail_lw if rail else bus_lw,
                zorder=2 if rail else 1)
    for sid, g in sh[sh.route_id == "79"].groupby("shape_id"):
        ax.plot(g.shape_pt_lon, g.shape_pt_lat, color=ACCENT, lw=r79_lw, solid_capstyle="round", zorder=4,
                path_effects=[pe.Stroke(linewidth=halo, foreground="white"), pe.Normal()])
    ax.text(-87.665, 41.7505, "79", ha="center", va="center", fontsize=fs79, fontweight="bold",
            color="white", zorder=6, bbox=dict(boxstyle="round,pad=0.28", fc=ACCENT, ec="white",
                                               lw=1.0 if report else 1.5))
    ax.text(-87.565, 41.905, "Lake\nMichigan", ha="center", va="center", fontsize=fslake, color=INK2,
            style="italic", zorder=6)
    ax.text(-87.6295, 41.8815, "the Loop", ha="center", va="center", fontsize=fsloop, color=INK2, zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc=PAPER, ec="none", alpha=0.9))
    out.parent.mkdir(parents=True, exist_ok=True)
    if report:
        fig.savefig(out, dpi=dpi, facecolor="white")
    else:
        fig.savefig(out, dpi=dpi, transparent=True)
    plt.close(fig)
    print(f"wrote {out.name}: {sh.route_id.nunique()} routes, {w_in:.2f} x {panel_h} in")


if __name__ == "__main__":
    main(report=sys.argv[1:] == ["report"])
