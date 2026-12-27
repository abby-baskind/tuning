"""Nitrogen sources and sinks summed over Narragansett Bay, from ROMS diagnostic files.

Units: every flux is returned in tonnes N per day. Positive sediment fluxes go into the water.

IMPORTANT: the saved benthic NO3, NH4 and O2 exchange diagnostics equal the true flux divided by the
thickness of the bottom layer (checked against the station files, 2005-07: ratio x thickness = 1.00).
They are multiplied by that thickness here. Denitrification and PON deposition do not need this.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.io import loadmat

TONNES = 14.007e-9      # mmol N to tonnes N
O2_PER_N = 9.21         # o2nh: O2 used per N respired to NH4
O2_PER_NITRIFIED = 2.0

FIELDS_3D = ["O2_uptake_nitrif", "O2_uptake_remin", "O2_uptake_zoopl", "O2_uptake_phyto_resp",
             "NO3_uptake", "P1_Production", "P2_Production"]
FIELDS_2D = ["NO3_benthic_flux_diagnostic", "NH4_benthic_flux_diagnostic",
             "benthic_denitrification_diagnostic", "PON_benthic_flux_diagnostic"]
NEEDS_THICKNESS = FIELDS_2D[:2]


def bay_cells(grid_file, mask_file):
    """Row, column, depth (m) and area (m2) of each bay cell."""
    with nc.Dataset(grid_file) as g:
        depth = np.ma.filled(g["h"][:], np.nan)
        area = 1 / (np.ma.filled(g["pm"][:], np.nan) * np.ma.filled(g["pn"][:], np.nan))
        water = np.ma.filled(g["mask_rho"][:], 0)
    mask = loadmat(mask_file)["mask_rho"]
    mask = mask if mask.shape == depth.shape else mask.T
    row, col = np.where((mask > 0) & (water > 0))
    return row, col, depth[row, col], area[row, col]


def layer_thickness(file, depth, zeta):
    """Thickness (m) of each layer. ROMS Vtransform = 2."""
    hc = float(file["hc"][...])
    s, stretch = file["s_w"][:], file["Cs_w"][:]
    scale = (hc * s[:, None] + depth * stretch[:, None]) / (hc + depth)
    return np.diff(zeta + (zeta + depth) * scale, axis=0)


def sum_file(path, cells, every=3):
    """Bay totals (mmol per day) for every third record of one diagnostic file."""
    row, col, depth, area = cells
    rows = []
    with nc.Dataset(path) as d:
        times = nc.num2date(d["ocean_time"][:], d["ocean_time"].units)
        for i in range(1, len(times), every):
            zeta = np.ma.filled(d["zeta"][i], 0)[row, col]
            thickness = layer_thickness(d, depth, zeta)
            out = {"Date": str(times[i])}
            for v in FIELDS_2D:
                x = np.ma.filled(d[v][i], 0)[row, col]
                out[v] = float((x * (thickness[0] if v in NEEDS_THICKNESS else 1) * area).sum())
            for v in FIELDS_3D:
                out[v] = float((np.ma.filled(d[v][i], 0)[:, row, col] * thickness * area).sum())
            rows.append(out)
    return rows


def bay_totals(run_folder, grid_file, mask_file, cache, workers=6):
    """Named daily fluxes in tonnes N per day. Slow the first time (about 10 minutes), then cached."""
    cache = Path(cache)
    if not cache.exists():
        files = sorted(Path(run_folder).glob("ocean_dia_*.nc"))
        with ProcessPoolExecutor(workers) as pool:
            parts = pool.map(partial(sum_file, cells=bay_cells(grid_file, mask_file)), files)
            pd.DataFrame([r for part in parts for r in part]).to_csv(cache, index=False)
    d = pd.read_csv(cache, parse_dates=["Date"]).set_index("Date") * TONNES
    out = pd.DataFrame({
        "Primary production": d["P1_Production"] + d["P2_Production"],
        "NO3 uptake by algae": d["NO3_uptake"],
        "Nitrification in water": -d["O2_uptake_nitrif"] / O2_PER_NITRIFIED,
        "Algae respiration to NH4": -d["O2_uptake_phyto_resp"] / O2_PER_N,
        "Zooplankton excretion to NH4": -d["O2_uptake_zoopl"] / O2_PER_N,
        "Detritus decay to NH4": -d["O2_uptake_remin"] / O2_PER_N,
        "Sediment NH4 release": d["NH4_benthic_flux_diagnostic"],
        "Sediment NO3 flux": d["NO3_benthic_flux_diagnostic"],
        "Sediment denitrification": d["benthic_denitrification_diagnostic"],
        "Organic N deposited": d["PON_benthic_flux_diagnostic"],
    })
    # Over months, pore water NO3 is near steady state: uptake + nitrification = denitrification.
    out["Sediment nitrification"] = out["Sediment denitrification"] + out["Sediment NO3 flux"]
    return out
