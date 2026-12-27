"""Construct a transparent observation-based marine detritus candidate."""

from __future__ import annotations

from pathlib import Path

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


OPEN_BOUNDARIES = ("west", "east", "south")
LIVING_PON_TRACERS = (
    "nanophy",
    "diatom",
    "habphytoplankton",
    "microzoo",
    "mesozoo",
)
CURRENT_DETRITUS_FLOOR_MMOL_N_M3 = 0.04


def detritus_from_total_pon(
    total_pon,
    living_pon,
    *,
    floor: float = CURRENT_DETRITUS_FLOOR_MMOL_N_M3,
) -> np.ndarray:
    """Subtract modeled living PON and retain a nonnegative empirical floor."""

    total = np.asarray(total_pon, dtype=float)
    living = np.asarray(living_pon, dtype=float)
    return np.maximum(total - living, float(floor))


def observation_support_by_boundary(
    observations: pd.DataFrame,
    grid_path: str | Path,
    *,
    scale_km: float = DEFAULT_PROXIMITY_SCALE_KM,
    max_distance_km: float = DEFAULT_MAX_DISTANCE_KM,
    source_boundary_map: dict[str, tuple[str, ...]] | None = None,
) -> pd.DataFrame:
    """Summarize how directly quality-controlled PON samples support each edge."""

    weighted = add_boundary_proximity(
        observations,
        grid_path,
        scale_km=scale_km,
        max_distance_km=max_distance_km,
    )
    weighted = _route_observation_weights(weighted, source_boundary_map)
    quality = weighted.loc[weighted["pon_mmol_m3"].notna()].copy()
    rows = []
    for side in OPEN_BOUNDARIES:
        distance = quality[f"distance_{side}_km"]
        eligible = quality[f"weight_{side}"] > 0
        nearest = float(distance.loc[eligible].min()) if eligible.any() else float("inf")
        if nearest <= 50.0:
            interpretation = "direct (nearest sample within 50 km)"
        elif nearest <= 100.0:
            interpretation = "proximate (nearest sample within 100 km)"
        else:
            interpretation = "extrapolative (no sample within 100 km)"
        rows.append(
            {
                "boundary": side,
                "nearest_sample_km": nearest,
                "pon_samples_within_50_km": int((eligible & (distance <= 50.0)).sum()),
                "pon_samples_within_100_km": int((eligible & (distance <= 100.0)).sum()),
                "pon_samples_with_positive_weight": int(eligible.sum()),
                "support_interpretation": interpretation,
            }
        )
    return pd.DataFrame(rows)


def _route_observation_weights(
    weighted: pd.DataFrame,
    source_boundary_map: dict[str, tuple[str, ...]] | None,
) -> pd.DataFrame:
    """Zero boundary weights for sources not assigned to those boundaries."""

    if source_boundary_map is None:
        return weighted
    routed = weighted.copy()
    for source, allowed_boundaries in source_boundary_map.items():
        unknown = set(allowed_boundaries).difference(OPEN_BOUNDARIES)
        if unknown:
            raise ValueError(f"Unknown boundaries for {source}: {sorted(unknown)}")
        source_rows = routed["source"].eq(source)
        for side in OPEN_BOUNDARIES:
            if side not in allowed_boundaries:
                routed.loc[source_rows, f"weight_{side}"] = 0.0
    return routed


def _model_particulate_climatology(
    boundary_path: str | Path,
    grid_path: str | Path,
    side: str,
    depth_edges_m: np.ndarray,
) -> pd.DataFrame:
    pieces = []
    for tracer in (*LIVING_PON_TRACERS, "detritus"):
        summary = model_boundary_depth_climatology(
            boundary_path,
            grid_path,
            tracer=tracer,
            side=side,
            depth_edges_m=depth_edges_m,
        )[["month", "depth_bin", "model_mean"]]
        pieces.append(summary.rename(columns={"model_mean": tracer}))
    merged = pieces[0]
    for piece in pieces[1:]:
        merged = merged.merge(piece, on=["month", "depth_bin"], how="outer")
    merged["living_pon_mmol_m3"] = merged[list(LIVING_PON_TRACERS)].sum(
        axis=1, min_count=len(LIVING_PON_TRACERS)
    )
    return merged


def build_candidate_detritus_climatology(
    observations: pd.DataFrame,
    boundary_path: str | Path,
    grid_path: str | Path,
    *,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
    scale_km: float = DEFAULT_PROXIMITY_SCALE_KM,
    max_distance_km: float = DEFAULT_MAX_DISTANCE_KM,
    floor: float = CURRENT_DETRITUS_FLOOR_MMOL_N_M3,
    source_boundary_map: dict[str, tuple[str, ...]] | None = None,
) -> pd.DataFrame:
    """Build monthly physical-depth candidates for west, east, and south.

    Total observed PON is proximity-weighted toward each boundary. Missing
    months are linearly interpolated around the annual cycle. Existing modeled
    phyto- and zooplankton nitrogen is then subtracted so that measured total
    PON is not assigned wholly to the detritus pool.
    """

    weighted = add_boundary_proximity(
        observations,
        grid_path,
        scale_km=scale_km,
        max_distance_km=max_distance_km,
    )
    weighted = _route_observation_weights(weighted, source_boundary_map)
    rows = []
    for side in OPEN_BOUNDARIES:
        observed = weighted_monthly_depth_climatology(
            weighted,
            "pon_mmol_m3",
            f"weight_{side}",
            depth_edges_m,
        )
        observed = cyclic_interpolate_monthly(observed, value_column="weighted_mean")
        observed = observed.rename(columns={"weighted_mean": "observed_total_pon_mmol_m3"})
        modeled = _model_particulate_climatology(
            boundary_path, grid_path, side, np.asarray(depth_edges_m, dtype=float)
        )
        candidate = observed.merge(modeled, on=["month", "depth_bin"], how="outer")
        candidate["candidate_detritus_mmol_n_m3"] = detritus_from_total_pon(
            candidate["observed_total_pon_mmol_m3"],
            candidate["living_pon_mmol_m3"],
            floor=floor,
        )
        candidate["boundary"] = side
        rows.append(candidate)
    return pd.concat(rows, ignore_index=True)


def sigma_center_depths(
    boundary_path: str | Path,
    grid_path: str | Path,
    side: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return positive ROMS rho-level depths and the wet mask for one edge."""

    if side not in OPEN_BOUNDARIES:
        raise ValueError(f"side must be one of {OPEN_BOUNDARIES}")
    indexer = {
        "west": {"xi_rho": 0},
        "east": {"xi_rho": -1},
        "south": {"eta_rho": 0},
    }[side]
    with xr.open_dataset(boundary_path) as boundary, xr.open_dataset(grid_path) as grid:
        if int(boundary["Vtransform"]) != 2:
            raise NotImplementedError("Only ROMS Vtransform=2 is supported")
        h = grid["h"].isel(indexer).values.astype(float)
        wet = grid["mask_rho"].isel(indexer).values.astype(bool)
        h2 = h[None, :]
        s = boundary["s_rho"].values[:, None]
        cs = boundary["Cs_r"].values[:, None]
        hc = float(boundary["hc"])
        z0 = (hc * s + h2 * cs) / (hc + h2)
        depth = -(h2 * z0)
    return depth, wet


def candidate_cross_section(
    climatology: pd.DataFrame,
    boundary_path: str | Path,
    grid_path: str | Path,
    *,
    side: str,
    month: int,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate one monthly depth-only candidate onto ROMS sigma centers."""

    if month not in range(1, 13):
        raise ValueError("month must be from 1 through 12")
    selected = climatology.loc[
        (climatology["boundary"] == side) & (climatology["month"] == month),
        ["depth_bin", "candidate_detritus_mmol_n_m3"],
    ].copy()
    labels = [f"{left:g}–{right:g}" for left, right in zip(depth_edges_m[:-1], depth_edges_m[1:])]
    selected["depth_bin"] = pd.Categorical(selected["depth_bin"], labels, ordered=True)
    selected = selected.sort_values("depth_bin")
    values = selected["candidate_detritus_mmol_n_m3"].to_numpy(dtype=float)
    centers = (np.asarray(depth_edges_m[:-1]) + np.asarray(depth_edges_m[1:])) / 2.0
    valid = np.isfinite(values)
    if valid.sum() < 2:
        raise ValueError(f"Fewer than two supported depth bins for {side}, month {month}")
    depth, wet = sigma_center_depths(boundary_path, grid_path, side)
    cross_section = np.interp(depth, centers[valid], values[valid])
    cross_section[:, ~wet] = np.nan
    return depth, cross_section


def candidate_detritus_array(
    climatology: pd.DataFrame,
    boundary_path: str | Path,
    grid_path: str | Path,
    *,
    side: str,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
) -> np.ndarray:
    """Return a full detritus boundary array with candidate wet-cell values.

    Existing land-cell values are retained. The two endpoint records in the
    14-record monthly boundary cycle use the climatology for their calendar
    month, so adjacent annual files remain continuous.
    """

    variable_name = f"detritus_{side}"
    with xr.open_dataset(boundary_path) as boundary:
        if variable_name not in boundary:
            raise KeyError(f"{variable_name!r} is not present in {boundary_path}")
        variable = boundary[variable_name]
        time_name = variable.dims[0]
        months = boundary[time_name].dt.month.values.astype(int)
        result = variable.values.astype(float).copy()

    depth, wet = sigma_center_depths(boundary_path, grid_path, side)
    centers = (np.asarray(depth_edges_m[:-1]) + np.asarray(depth_edges_m[1:])) / 2.0
    labels = [f"{left:g}–{right:g}" for left, right in zip(depth_edges_m[:-1], depth_edges_m[1:])]
    selected = climatology.loc[climatology["boundary"] == side].copy()
    selected["depth_bin"] = pd.Categorical(selected["depth_bin"], labels, ordered=True)

    for time_index, month in enumerate(months):
        profile = (
            selected.loc[selected["month"] == month]
            .sort_values("depth_bin")["candidate_detritus_mmol_n_m3"]
            .to_numpy(dtype=float)
        )
        valid = np.isfinite(profile)
        if valid.sum() < 2:
            raise ValueError(f"Fewer than two supported depth bins for {side}, month {month}")
        interpolated = np.interp(depth, centers[valid], profile[valid])
        result[time_index][:, wet] = interpolated[:, wet]
    return result


def update_detritus_variables_in_place(
    boundary_path: str | Path,
    climatology: pd.DataFrame,
    grid_path: str | Path,
    *,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
) -> pd.DataFrame:
    """Update only the three detritus arrays in an already copied NetCDF file."""

    from netCDF4 import Dataset

    path = Path(boundary_path)
    replacements = {
        side: candidate_detritus_array(
            climatology,
            path,
            grid_path,
            side=side,
            depth_edges_m=depth_edges_m,
        )
        for side in OPEN_BOUNDARIES
    }
    with Dataset(path, mode="r+") as dataset:
        for side, values in replacements.items():
            variable = dataset.variables[f"detritus_{side}"]
            variable[:] = values.astype(variable.dtype)
            variable.setncattr(
                "candidate_method",
                "proximity-weighted observed total PON minus modeled living PON; 0.04 floor",
            )
        dataset.sync()

    rows = []
    with xr.open_dataset(path) as updated:
        for side, expected in replacements.items():
            actual = updated[f"detritus_{side}"].values.astype(float)
            if not np.allclose(actual, expected, rtol=1e-6, atol=1e-7, equal_nan=True):
                raise RuntimeError(f"Written values do not match candidate for {side}: {path}")
            _, wet = sigma_center_depths(path, grid_path, side)
            wet_values = actual[:, :, wet]
            rows.append(
                {
                    "file": path.name,
                    "boundary": side,
                    "wet_minimum_mmol_n_m3": float(np.nanmin(wet_values)),
                    "wet_mean_mmol_n_m3": float(np.nanmean(wet_values)),
                    "wet_maximum_mmol_n_m3": float(np.nanmax(wet_values)),
                }
            )
    return pd.DataFrame(rows)
