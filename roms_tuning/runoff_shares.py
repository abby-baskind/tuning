"""Share the urban runoff nitrogen among the bay inflows, using paved land.

Used by notebooks/evaluation/RunoffShares.ipynb.

1. Keep only land that drains straight to the bay (rivers already carry the rest).
2. Give each 30 m square of that land to the nearest inflow on the same part of the bay.
3. An inflow's share is its part of the total paved area.
"""
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import Transformer
from rasterio.features import rasterize

from roms_tuning.river_nitrogen import APPLIED_COLOR, OUTSIDE_BAY, SUGGESTED_COLOR, _clean

MAP_CRS = 5070          # projection of the paved-land maps, in meters
CELL_KM2 = 0.0009       # one 30 m square


def load_paved(folder, years):
    """Percent paved for each year (0-100, no data = 0), and the map's position."""
    paved = {}
    for year in years:
        with rasterio.open(Path(folder) / f"NLCD_paved_percent_{year}_NarrBay.tif") as src:
            values = src.read(1).astype("float32")
            transform = src.transform
        paved[year] = np.where(values <= 100, values, 0)
    return paved, transform


def load_subwatersheds(folder):
    """The small (HUC12) watersheds that drain to Narragansett Bay, with short codes such as "0903"."""
    file = f"zip://{Path(folder) / 'WBD_01_HU2_Shape.zip'}!Shape/WBDHU12.shp"
    sheds = gpd.read_file(file).to_crs(MAP_CRS)
    sheds.columns = [c.lower() for c in sheds.columns]
    sheds = sheds[sheds["huc12"].str[:8].isin(["01090003", "01090004"])].copy()
    # Blackstone codes get a "B" so they cannot be confused with the others
    sheds["code"] = np.where(sheds["huc12"].str[:8] == "01090003", "B", "") + sheds["huc12"].str[8:]
    return sheds.set_index("code")[["name", "geometry"]]


def load_inflows(riverinfo, grid):
    """Map position of each bay inflow, from its model grid cell.

    The Lat column in riverinfo.csv is shifted by one row, so the grid cell is used instead.
    """
    table = pd.read_csv(riverinfo)
    table.columns = table.columns.str.strip()
    names = table["River Name"].str.strip()
    with xr.open_dataset(grid) as ds:
        xi, eta = table["River Xi"].to_numpy(), table["River Eta"].to_numpy()
        lon, lat = ds["lon_rho"].values[eta, xi], ds["lat_rho"].values[eta, xi]
    x, y = Transformer.from_crs(4326, MAP_CRS, always_xy=True).transform(lon, lat)
    inflows = pd.DataFrame({"x": x, "y": y}).groupby(names.to_numpy(), sort=False).mean()
    return inflows.drop(OUTSIDE_BAY)


def assign_land(paved, sheds, inflows, choices, transform):
    """Give each square of land to the nearest inflow allowed for its watershed.

    paved: {year: map of percent paved}. choices: {watershed code: [inflow names]}.
    Returns the paved area (km2) by year, watershed and inflow, and a map of the watersheds used.
    """
    shape = next(iter(paved.values())).shape
    used = np.zeros(shape, dtype=bool)
    parts = []
    for code, allowed in choices.items():
        inside = rasterize([sheds.loc[code, "geometry"]], out_shape=shape, transform=transform) == 1
        used |= inside
        rows, cols = np.nonzero(inside)
        x = transform.c + (cols + 0.5) * transform.a
        y = transform.f + (rows + 0.5) * transform.e
        distance = [np.hypot(x - inflows.loc[n, "x"], y - inflows.loc[n, "y"]) for n in allowed]
        nearest = np.argmin(distance, axis=0)
        for year, values in paved.items():
            area = np.bincount(nearest, weights=values[rows, cols] / 100 * CELL_KM2, minlength=len(allowed))
            parts += [(year, code, name, km2) for name, km2 in zip(allowed, area)]
    return pd.DataFrame(parts, columns=["Year", "Watershed", "Inflow", "km2"]), used


def runoff_shares(table, watersheds, inflows, years=None):
    """Percent of the runoff for each inflow, from the average paved area of the chosen years."""
    keep = table["Watershed"].isin(list(watersheds))
    if years is not None:
        keep &= table["Year"].isin(years)
    area = table[keep].groupby("Inflow")["km2"].sum().reindex(inflows.index, fill_value=0)
    return 100 * area / area.sum()


def plot_land(paved, used, sheds, choices, inflows, shares, transform, labels):
    """Map of the paved land that counts, with each inflow's share as a circle.

    labels: {inflow: (short name, x offset, y offset in points)}
    """
    rows, cols = np.nonzero(used)
    top, bottom, left, right = rows.min() - 60, rows.max() + 60, cols.min() - 60, cols.max() + 60
    view = slice(top, bottom), slice(left, right)
    x0, y1 = transform.c + left * transform.a, transform.f + top * transform.e
    extent = (x0, x0 + (right - left) * transform.a, y1 + (bottom - top) * transform.e, y1)
    fig, ax = plt.subplots(figsize=(8.5, 10))
    # Land already counted in a river is faint; land that counts here is dark
    ax.imshow(np.where(used[view], np.nan, paved[view]), extent=extent, cmap="Greys", vmin=0, vmax=300)
    ax.imshow(np.where(used[view], paved[view], np.nan), extent=extent, cmap="Greys", vmin=0, vmax=110)
    sheds.loc[list(choices)].dissolve().boundary.plot(ax=ax, color="black", lw=1)
    ax.scatter(inflows["x"], inflows["y"], s=70 * shares, color=SUGGESTED_COLOR, alpha=0.55, edgecolor="white", zorder=3)
    ax.scatter(inflows["x"], inflows["y"], s=8, color="black", zorder=4)
    for name, (short, dx, dy) in labels.items():
        ax.annotate(f"{short} {shares[name]:.0f}%", inflows.loc[name, ["x", "y"]], xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx > 0 else "right", va="center", fontsize=9, zorder=5,
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1),
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.6))
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_xticks([])
    ax.set_yticks([])
    return fig


def plot_shares(shares, cases, equal):
    """Bars of each inflow's share, a thin line for the range over other choices, and the equal share."""
    order = shares.sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 5.8))
    ax.barh(y, shares[order], 0.65, color=SUGGESTED_COLOR, label="Share from paved land")
    ax.hlines(y, cases.min(axis=1)[order], cases.max(axis=1)[order], color="black", lw=1.5, label="Range if a choice is changed")
    ax.axvline(equal, color=APPLIED_COLOR, lw=2.5, label=f"Equal share used now ({equal:.1f}%)")
    ax.set_yticks(y, order)
    ax.set_xlabel("Percent of the runoff nitrogen")
    ax.legend(frameon=False, loc="lower right")
    _clean(ax)
    return fig


def plot_load_by_inflow(now, equal, new):
    """Added load at each inflow: now, the smaller total in equal shares, and with runoff shared by paved land."""
    order = new.sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 5.8))
    ax.barh(y, new[order], 0.65, color=SUGGESTED_COLOR, label="Suggested total, runoff shared by paved land")
    ax.axvline(equal, color="black", lw=1.5, ls="--", label=f"Suggested total, equal shares ({equal:.1f})")
    ax.axvline(now, color=APPLIED_COLOR, lw=2.5, label=f"Added now ({now:.1f})")
    ax.set_yticks(y, order)
    ax.set_xlabel("Added load, million mol N per year")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.12))
    _clean(ax)
    return fig
