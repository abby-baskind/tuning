"""Build a 2005 observation-scaled NO3 boundary while retaining spatial gradients."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr

from roms_tuning.marine_boundary_analysis import (
    DEFAULT_DEPTH_EDGES_M,
    DEFAULT_MAX_DISTANCE_KM,
    DEFAULT_PROXIMITY_SCALE_KM,
    add_boundary_proximity,
    cyclic_interpolate_monthly,
    model_boundary_depth_climatology,
    weighted_monthly_depth_climatology,
)
from roms_tuning.marine_boundary_detritus import OPEN_BOUNDARIES, sigma_center_depths


def nox_observation_support_by_boundary(
    observations: pd.DataFrame,
    grid_path: str | Path,
    *,
    weighting_method: str = "gaussian",
    scale_km: float = DEFAULT_PROXIMITY_SCALE_KM,
    max_distance_km: float = DEFAULT_MAX_DISTANCE_KM,
) -> pd.DataFrame:
    """Summarize spatial support from quality-controlled NOx observations."""

    weighted = add_boundary_proximity(
        observations,
        grid_path,
        weighting_method=weighting_method,
        scale_km=scale_km,
        max_distance_km=max_distance_km,
    )
    quality = weighted.loc[weighted["nox_mmol_m3"].notna()]
    rows = []
    for side in OPEN_BOUNDARIES:
        distance = quality[f"distance_{side}_km"]
        rows.append(
            {
                "boundary": side,
                "nearest_sample_km": float(distance.min()),
                "nox_samples_within_50_km": int((distance <= 50.0).sum()),
                "nox_samples_within_100_km": int((distance <= 100.0).sum()),
                "nox_samples_with_positive_weight": int(
                    (quality[f"weight_{side}"] > 0).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def build_no3_scaling_climatology(
    observations: pd.DataFrame,
    boundary_path: str | Path,
    grid_path: str | Path,
    *,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
    weighting_method: str = "gaussian",
    scale_km: float = DEFAULT_PROXIMITY_SCALE_KM,
    max_distance_km: float = DEFAULT_MAX_DISTANCE_KM,
    minimum_model_mean: float = 1.0e-6,
) -> pd.DataFrame:
    """Calculate monthly, physical-depth scaling for each open boundary.

    Observed NOx is used as the model-NO3 target because the model has no
    separate nitrite tracer. Scaling is undefined where the current depth-bin
    mean is effectively zero; callers must not silently fill those cells.
    """

    weighted = add_boundary_proximity(
        observations,
        grid_path,
        weighting_method=weighting_method,
        scale_km=scale_km,
        max_distance_km=max_distance_km,
    )
    rows = []
    for side in OPEN_BOUNDARIES:
        observed = weighted_monthly_depth_climatology(
            weighted,
            "nox_mmol_m3",
            f"weight_{side}",
            depth_edges_m,
        )
        observed = cyclic_interpolate_monthly(observed, value_column="weighted_mean")
        observed = observed.rename(columns={"weighted_mean": "observed_nox_target_mmol_m3"})
        current = model_boundary_depth_climatology(
            boundary_path,
            grid_path,
            tracer="NO3",
            side=side,
            depth_edges_m=depth_edges_m,
        ).rename(columns={"model_mean": "current_no3_mean_mmol_m3"})
        scaling = observed.merge(current, on=["month", "depth_bin"], how="outer")
        denominator = scaling["current_no3_mean_mmol_m3"].where(
            scaling["current_no3_mean_mmol_m3"] > minimum_model_mean
        )
        scaling["scale_factor"] = scaling["observed_nox_target_mmol_m3"] / denominator
        scaling["target_minus_current_mmol_m3"] = (
            scaling["observed_nox_target_mmol_m3"]
            - scaling["current_no3_mean_mmol_m3"]
        )
        scaling["boundary"] = side
        rows.append(scaling)
    result = pd.concat(rows, ignore_index=True)
    result.attrs["weighting_method"] = weighting_method
    result.attrs["scale_km"] = float(scale_km)
    result.attrs["max_distance_km"] = float(max_distance_km)
    return result


def candidate_no3_array(
    scaling_climatology: pd.DataFrame,
    boundary_path: str | Path,
    grid_path: str | Path,
    *,
    side: str,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
) -> np.ndarray:
    """Scale current wet-cell NO3 by month and physical depth.

    At a common month and physical depth every cell receives the same scale
    factor, preserving the current field's relative along-boundary gradient.
    Land-cell values remain exactly as supplied in the source file.
    """

    variable_name = f"NO3_{side}"
    with xr.open_dataset(boundary_path) as boundary:
        if variable_name not in boundary:
            raise KeyError(f"{variable_name!r} is not present in {boundary_path}")
        variable = boundary[variable_name]
        time_name = variable.dims[0]
        months = boundary[time_name].dt.month.values.astype(int)
        current = variable.values.astype(float)
        candidate = current.copy()

    depth, wet = sigma_center_depths(boundary_path, grid_path, side)
    centers = (np.asarray(depth_edges_m[:-1]) + np.asarray(depth_edges_m[1:])) / 2.0
    labels = [f"{left:g}–{right:g}" for left, right in zip(depth_edges_m[:-1], depth_edges_m[1:])]
    selected = scaling_climatology.loc[scaling_climatology["boundary"] == side].copy()
    selected["depth_bin"] = pd.Categorical(selected["depth_bin"], labels, ordered=True)

    for time_index, month in enumerate(months):
        monthly = selected.loc[selected["month"] == month].sort_values("depth_bin")
        factors = monthly["scale_factor"].to_numpy(dtype=float)
        valid = np.isfinite(factors)
        if valid.sum() < 2:
            raise ValueError(f"Fewer than two finite NO3 scale factors for {side}, month {month}")
        scale_at_sigma = np.interp(depth, centers[valid], factors[valid])
        candidate[time_index][:, wet] = current[time_index][:, wet] * scale_at_sigma[:, wet]
    return candidate


def no3_candidate_cross_section(
    scaling_climatology: pd.DataFrame,
    boundary_path: str | Path,
    grid_path: str | Path,
    *,
    side: str,
    month: int,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return depth, current NO3, and candidate NO3 for one calendar month."""

    if month not in range(1, 13):
        raise ValueError("month must be from 1 through 12")
    candidate = candidate_no3_array(
        scaling_climatology,
        boundary_path,
        grid_path,
        side=side,
        depth_edges_m=depth_edges_m,
    )
    depth, wet = sigma_center_depths(boundary_path, grid_path, side)
    with xr.open_dataset(boundary_path) as boundary:
        variable = boundary[f"NO3_{side}"]
        time_name = variable.dims[0]
        matches = np.flatnonzero(boundary[time_name].dt.month.values == month)
        if len(matches) == 0:
            raise ValueError(f"No month {month} record in {boundary_path}")
        index = int(matches[0])
        current = variable.isel({time_name: index}).values.astype(float)
    current[:, ~wet] = np.nan
    selected_candidate = candidate[index].copy()
    selected_candidate[:, ~wet] = np.nan
    return depth, current, selected_candidate


def update_no3_variables_in_place(
    boundary_path: str | Path,
    scaling_climatology: pd.DataFrame,
    grid_path: str | Path,
    *,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
    weighting_method: str = "gaussian",
    scale_km: float = DEFAULT_PROXIMITY_SCALE_KM,
) -> pd.DataFrame:
    """Update only west, east, and south NO3 arrays in an existing copy."""

    from netCDF4 import Dataset

    path = Path(boundary_path)
    replacements = {
        side: candidate_no3_array(
            scaling_climatology,
            path,
            grid_path,
            side=side,
            depth_edges_m=depth_edges_m,
        )
        for side in OPEN_BOUNDARIES
    }
    with Dataset(path, mode="r+") as dataset:
        for side, values in replacements.items():
            variable = dataset.variables[f"NO3_{side}"]
            variable[:] = values.astype(variable.dtype)
            variable.setncattr(
                "candidate_method",
                "current horizontal pattern scaled to observed NOx by month and physical depth",
            )
            variable.setncattr("candidate_weighting_method", weighting_method)
            variable.setncattr("candidate_gaussian_scale_km", float(scale_km))
        dataset.sync()

    rows = []
    with xr.open_dataset(path) as updated:
        for side, expected in replacements.items():
            actual = updated[f"NO3_{side}"].values.astype(float)
            if not np.allclose(actual, expected, rtol=1e-6, atol=1e-7, equal_nan=True):
                raise RuntimeError(f"Written NO3 values do not match candidate for {side}: {path}")
            _, wet = sigma_center_depths(path, grid_path, side)
            wet_values = actual[:, :, wet]
            rows.append(
                {
                    "file": path.name,
                    "boundary": side,
                    "wet_minimum_mmol_m3": float(np.nanmin(wet_values)),
                    "wet_mean_mmol_m3": float(np.nanmean(wet_values)),
                    "wet_maximum_mmol_m3": float(np.nanmax(wet_values)),
                }
            )
    return pd.DataFrame(rows)


def annual_boundary_files(
    boundary_root: str | Path,
    years: Iterable[int],
    *,
    pattern: str = "*_Baskind_TS.nc",
) -> list[Path]:
    """Resolve one annual boundary file for each requested year."""

    root = Path(boundary_root)
    available = {}
    for path in root.glob(pattern):
        match = re.search(r"_(\d{4})_Baskind_TS\.nc$", path.name)
        if match:
            available[int(match.group(1))] = path
    requested = [int(year) for year in years]
    missing = [year for year in requested if year not in available]
    if missing:
        raise FileNotFoundError(
            f"No annual boundary files for years {missing} in {root}"
        )
    if not requested:
        raise ValueError("At least one boundary year is required")
    return [available[year] for year in requested]


def write_no3_boundary_files(
    observations: pd.DataFrame,
    boundary_files: Iterable[str | Path],
    grid_path: str | Path,
    output_directory: str | Path,
    *,
    weighting_method: str = "gaussian",
    scale_km: float = DEFAULT_PROXIMITY_SCALE_KM,
    max_distance_km: float = DEFAULT_MAX_DISTANCE_KM,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
    data_selection: str = "all configured observations",
) -> pd.DataFrame:
    """Write NO3-only candidate copies for selected annual boundary files.

    Source files are copied into a new output directory. Only NO3_west,
    NO3_east, and NO3_south are updated; existing files are never overwritten.
    Results are staged in a sibling directory and published only after all
    requested annual files and their audit have been written successfully.
    """

    sources = [Path(path) for path in boundary_files]
    if not sources:
        raise ValueError("At least one annual boundary file is required")
    missing_sources = [path for path in sources if not path.is_file()]
    if missing_sources:
        raise FileNotFoundError(
            "Missing annual boundary files:\n" + "\n".join(map(str, missing_sources))
        )
    if weighting_method not in {"gaussian", "unweighted"}:
        raise ValueError("weighting_method must be 'gaussian' or 'unweighted'")

    output = Path(output_directory)
    staging = output.with_name(f"{output.name}.building")
    if output.exists() or staging.exists():
        raise FileExistsError(
            f"Output or staging directory already exists: {output} ; {staging}"
        )
    staging.mkdir(parents=True)

    audit_rows = []
    for source in sources:
        scaling = build_no3_scaling_climatology(
            observations,
            source,
            grid_path,
            depth_edges_m=depth_edges_m,
            weighting_method=weighting_method,
            scale_km=scale_km,
            max_distance_km=max_distance_km,
        )
        destination = staging / source.name
        shutil.copy2(source, destination)
        annual_audit = update_no3_variables_in_place(
            destination,
            scaling,
            grid_path,
            depth_edges_m=depth_edges_m,
            weighting_method=weighting_method,
            scale_km=scale_km,
        )
        annual_audit["source_file"] = str(source)
        annual_audit["output_file"] = str(output / destination.name)
        annual_audit["weighting_method"] = weighting_method
        annual_audit["scale_km"] = float(scale_km)
        annual_audit["max_distance_km"] = float(max_distance_km)
        annual_audit["data_selection"] = data_selection
        audit_rows.append(annual_audit)

    audit = pd.concat(audit_rows, ignore_index=True)
    audit.to_csv(staging / "no3_boundary_write_audit.csv", index=False)
    (staging / "README.txt").write_text(
        "NO3-only observation-based boundary candidate files.\n"
        f"Weighting: {weighting_method}; Gaussian scale: {scale_km:g} km; "
        f"maximum distance: {max_distance_km:g} km.\n"
        f"Observation selection: {data_selection}.\n"
        "Only NO3_west, NO3_east, and NO3_south were updated. Other variables "
        "were copied from the source annual files.\n"
        "See no3_boundary_write_audit.csv for per-file summaries.\n",
        encoding="utf-8",
    )
    staging.rename(output)
    return audit
