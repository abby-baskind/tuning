"""Depth-resolved climatology and relationship tools for marine nutrients."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import xarray as xr


DEFAULT_DEPTH_EDGES_M = np.arange(0.0, 81.0, 10.0)
DEFAULT_PROXIMITY_SCALE_KM = 50.0
DEFAULT_MAX_DISTANCE_KM = 250.0


def depth_bin_labels(depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M) -> list[str]:
    """Return compact labels for consecutive depth-bin edges."""

    return [f"{left:g}–{right:g}" for left, right in zip(depth_edges_m[:-1], depth_edges_m[1:])]


def add_depth_bins(
    observations: pd.DataFrame,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
) -> pd.DataFrame:
    """Assign left-closed depth bins, including the final upper edge."""

    result = observations.copy()
    edges = np.asarray(depth_edges_m, dtype=float).copy()
    edges[-1] = np.nextafter(edges[-1], np.inf)
    result["depth_bin"] = pd.cut(
        result["depth_m"],
        bins=edges,
        labels=depth_bin_labels(np.asarray(depth_edges_m, dtype=float)),
        right=False,
        include_lowest=True,
        ordered=True,
    )
    return result


def collapse_sample_replicates(observations: pd.DataFrame) -> pd.DataFrame:
    """Collapse samples sharing source, cast location, time, and depth by median."""

    keys = [
        "source",
        "cruise_id",
        "station_id",
        "datetime_utc",
        "longitude",
        "latitude",
        "depth_m",
    ]
    numeric = [
        column
        for column in (
            "temperature_c",
            "practical_salinity",
            "density_kg_m3",
            "nox_mmol_m3",
            "silicate_mmol_m3",
            "ammonium_mmol_m3",
            "phosphate_mmol_m3",
            "oxygen_mmol_m3",
            "pon_mmol_m3",
            "poc_mmol_m3",
            "observed_cn_molar",
        )
        if column in observations
    ]
    grouped = (
        observations.groupby(keys, dropna=False, observed=True)[numeric]
        .median()
        .reset_index()
    )
    replicate_count = (
        observations.groupby(keys, dropna=False, observed=True)
        .size()
        .reset_index(name="replicate_count")
    )
    return grouped.merge(replicate_count, on=keys, how="left")


def monthly_depth_climatology(
    observations: pd.DataFrame,
    variable: str,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
) -> pd.DataFrame:
    """Calculate unweighted monthly statistics after replicate collapse."""

    work = add_depth_bins(collapse_sample_replicates(observations), depth_edges_m)
    work["month"] = work["datetime_utc"].dt.month
    work = work.dropna(subset=[variable, "month", "depth_bin"])
    summary = (
        work.groupby(["month", "depth_bin"], observed=True)[variable]
        .agg(
            sample_count="size",
            mean="mean",
            median="median",
            standard_deviation="std",
            q25=lambda values: values.quantile(0.25),
            q75=lambda values: values.quantile(0.75),
        )
        .reset_index()
    )
    source_counts = (
        work.groupby(["month", "depth_bin"], observed=True)["source"]
        .nunique()
        .reset_index(name="source_count")
    )
    return summary.merge(source_counts, on=["month", "depth_bin"], how="left")


def _unit_sphere_xyz(longitude, latitude) -> np.ndarray:
    longitude = np.deg2rad(np.asarray(longitude, dtype=float))
    latitude = np.deg2rad(np.asarray(latitude, dtype=float))
    return np.column_stack(
        (
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        )
    )


def proximity_weights(
    distance_km,
    *,
    scale_km: float = DEFAULT_PROXIMITY_SCALE_KM,
    max_distance_km: float = DEFAULT_MAX_DISTANCE_KM,
) -> np.ndarray:
    """Gaussian proximity weights with an explicit maximum distance."""

    distance = np.asarray(distance_km, dtype=float)
    weights = np.exp(-0.5 * (distance / scale_km) ** 2)
    weights[(~np.isfinite(distance)) | (distance > max_distance_km)] = 0.0
    return weights


def add_boundary_proximity(
    observations: pd.DataFrame,
    grid_path: str | Path,
    *,
    weighting_method: str = "gaussian",
    scale_km: float = DEFAULT_PROXIMITY_SCALE_KM,
    max_distance_km: float = DEFAULT_MAX_DISTANCE_KM,
) -> pd.DataFrame:
    """Add boundary distances and Gaussian or unweighted influence weights."""

    if weighting_method not in {"gaussian", "unweighted"}:
        raise ValueError("weighting_method must be 'gaussian' or 'unweighted'")
    if scale_km <= 0 or max_distance_km <= 0:
        raise ValueError("scale_km and max_distance_km must be positive")

    result = observations.copy()
    valid = result["longitude"].notna() & result["latitude"].notna()
    observation_xyz = _unit_sphere_xyz(
        result.loc[valid, "longitude"], result.loc[valid, "latitude"]
    )
    with xr.open_dataset(grid_path) as grid:
        edge_indexers = {
            "west": {"xi_rho": 0},
            "east": {"xi_rho": -1},
            "south": {"eta_rho": 0},
        }
        for side, indexer in edge_indexers.items():
            wet = grid["mask_rho"].isel(indexer).values.astype(bool)
            longitude = grid["lon_rho"].isel(indexer).values[wet]
            latitude = grid["lat_rho"].isel(indexer).values[wet]
            tree = cKDTree(_unit_sphere_xyz(longitude, latitude))
            chord_distance = tree.query(observation_xyz, k=1)[0]
            angular_distance = 2.0 * np.arcsin(np.clip(chord_distance / 2.0, 0.0, 1.0))
            distance = pd.Series(np.nan, index=result.index, dtype=float)
            distance.loc[valid] = 6371.0088 * angular_distance
            result[f"distance_{side}_km"] = distance
            if weighting_method == "unweighted":
                result[f"weight_{side}"] = valid.astype(float)
            else:
                result[f"weight_{side}"] = proximity_weights(
                    distance, scale_km=scale_km, max_distance_km=max_distance_km
                )
    return result


def weighted_monthly_depth_climatology(
    observations: pd.DataFrame,
    variable: str,
    weight_column: str,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
) -> pd.DataFrame:
    """Calculate weighted monthly mean, spread, and effective sample size."""

    work = add_depth_bins(collapse_sample_replicates(observations), depth_edges_m)
    # Replicate collapse removes observation-level weights; restore one weight per group
    # from the median location/depth record because all replicates share a location.
    keys = ["source", "cruise_id", "station_id", "datetime_utc", "longitude", "latitude", "depth_m"]
    weights = (
        observations.groupby(keys, dropna=False, observed=True)[weight_column]
        .median()
        .reset_index()
    )
    work = work.merge(weights, on=keys, how="left")
    work["month"] = work["datetime_utc"].dt.month
    work = work.dropna(subset=[variable, weight_column, "month", "depth_bin"])
    work = work[work[weight_column] > 0].copy()

    rows = []
    for (month, depth_bin), group in work.groupby(["month", "depth_bin"], observed=True):
        values = group[variable].to_numpy(dtype=float)
        weights_array = group[weight_column].to_numpy(dtype=float)
        weight_sum = weights_array.sum()
        weighted_mean = np.sum(weights_array * values) / weight_sum
        weighted_variance = np.sum(weights_array * (values - weighted_mean) ** 2) / weight_sum
        effective_n = weight_sum**2 / np.sum(weights_array**2)
        rows.append(
            {
                "month": int(month),
                "depth_bin": depth_bin,
                "raw_sample_count": len(group),
                "source_count": group["source"].nunique(),
                "weight_sum": weight_sum,
                "effective_sample_size": effective_n,
                "weighted_mean": weighted_mean,
                "weighted_standard_deviation": np.sqrt(weighted_variance),
            }
        )
    return pd.DataFrame(rows)


def weighted_annual_depth_anomalies(
    observations: pd.DataFrame,
    variable: str,
    weight_column: str,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
    *,
    minimum_months: int = 3,
) -> pd.DataFrame:
    """Calculate season-adjusted annual anomalies by depth.

    Replicates are collapsed first. Each year-month-depth mean is proximity
    weighted, the seasonal reference is the equally weighted mean of annual
    means for each month and depth, and each annual anomaly equally averages
    its available months. ``minimum_months`` identifies years with sparse
    seasonal coverage; those rows are retained with ``coverage_adequate=False``.
    """
    keys = [
        "source", "cruise_id", "station_id", "datetime_utc", "longitude",
        "latitude", "depth_m",
    ]
    required = {*keys, variable, weight_column}
    missing = sorted(required.difference(observations.columns))
    if missing:
        raise KeyError(f"Missing columns for annual anomalies: {missing}")

    work = add_depth_bins(collapse_sample_replicates(observations), depth_edges_m)
    weights = (
        observations.groupby(keys, dropna=False, observed=True)[weight_column]
        .median()
        .reset_index()
    )
    work = work.merge(weights, on=keys, how="left", validate="one_to_one")
    work["year"] = work["datetime_utc"].dt.year
    work["month"] = work["datetime_utc"].dt.month
    work = work.dropna(subset=[variable, weight_column, "year", "month", "depth_bin"])
    work = work.loc[work[weight_column] > 0].copy()

    monthly_rows = []
    for (year, month, depth_bin), group in work.groupby(
        ["year", "month", "depth_bin"], observed=True
    ):
        values = group[variable].to_numpy(dtype=float)
        sample_weights = group[weight_column].to_numpy(dtype=float)
        weight_sum = sample_weights.sum()
        monthly_rows.append(
            {
                "year": int(year),
                "month": int(month),
                "depth_bin": depth_bin,
                "weighted_month_mean": float(np.sum(sample_weights * values) / weight_sum),
                "sample_count": len(group),
                "effective_sample_size": float(
                    weight_sum**2 / np.sum(sample_weights**2)
                ),
            }
        )
    monthly = pd.DataFrame(monthly_rows)
    if monthly.empty:
        return pd.DataFrame(
            columns=[
                "year", "depth_bin", "annual_anomaly", "month_count",
                "sample_count", "sum_monthly_effective_n", "source_count",
                "coverage_adequate",
            ]
        )

    seasonal_reference = (
        monthly.groupby(["month", "depth_bin"], observed=True)["weighted_month_mean"]
        .mean()
        .rename("seasonal_reference")
        .reset_index()
    )
    monthly = monthly.merge(
        seasonal_reference, on=["month", "depth_bin"], how="left", validate="many_to_one"
    )
    monthly["monthly_anomaly"] = (
        monthly["weighted_month_mean"] - monthly["seasonal_reference"]
    )

    annual_rows = []
    for (year, depth_bin), group in monthly.groupby(
        ["year", "depth_bin"], observed=True
    ):
        month_count = int(group["month"].nunique())
        annual_rows.append(
            {
                "year": int(year),
                "depth_bin": depth_bin,
                "annual_anomaly": float(group["monthly_anomaly"].mean()),
                "month_count": month_count,
                "sample_count": int(group["sample_count"].sum()),
                "sum_monthly_effective_n": float(group["effective_sample_size"].sum()),
                "source_count": int(
                    work.loc[
                        (work["year"] == year) & (work["depth_bin"] == depth_bin),
                        "source",
                    ].nunique()
                ),
                "coverage_adequate": month_count >= minimum_months,
            }
        )
    return pd.DataFrame(annual_rows)


def weighted_annual_depth_anomalies(
    observations: pd.DataFrame,
    variable: str,
    weight_column: str,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
    *,
    minimum_months: int = 3,
) -> pd.DataFrame:
    """Calculate season-adjusted annual anomalies by depth.

    Replicates are collapsed first. Each year-month-depth mean is proximity
    weighted, the seasonal reference is the equally weighted mean of annual
    means for each month and depth, and each annual anomaly equally averages
    its available months. ``minimum_months`` identifies years with sparse
    seasonal coverage; those rows are retained with ``coverage_adequate=False``.
    """

    keys = [
        "source", "cruise_id", "station_id", "datetime_utc", "longitude",
        "latitude", "depth_m",
    ]
    required = {*keys, variable, weight_column}
    missing = sorted(required.difference(observations.columns))
    if missing:
        raise KeyError(f"Missing columns for annual anomalies: {missing}")

    work = add_depth_bins(collapse_sample_replicates(observations), depth_edges_m)
    weights = (
        observations.groupby(keys, dropna=False, observed=True)[weight_column]
        .median()
        .reset_index()
    )
    work = work.merge(weights, on=keys, how="left", validate="one_to_one")
    work["year"] = work["datetime_utc"].dt.year
    work["month"] = work["datetime_utc"].dt.month
    work = work.dropna(
        subset=[variable, weight_column, "year", "month", "depth_bin"]
    )
    work = work.loc[work[weight_column] > 0].copy()

    monthly_rows = []
    for (year, month, depth_bin), group in work.groupby(
        ["year", "month", "depth_bin"], observed=True
    ):
        values = group[variable].to_numpy(dtype=float)
        sample_weights = group[weight_column].to_numpy(dtype=float)
        weight_sum = sample_weights.sum()
        monthly_rows.append(
            {
                "year": int(year),
                "month": int(month),
                "depth_bin": depth_bin,
                "weighted_month_mean": float(np.sum(sample_weights * values) / weight_sum),
                "sample_count": len(group),
                "effective_sample_size": float(
                    weight_sum**2 / np.sum(sample_weights**2)
                ),
                "source_count": int(group["source"].nunique()),
            }
        )
    monthly = pd.DataFrame(monthly_rows)
    if monthly.empty:
        return pd.DataFrame(
            columns=[
                "year", "depth_bin", "annual_anomaly", "month_count",
                "sample_count", "sum_monthly_effective_n", "source_count",
                "coverage_adequate",
            ]
        )

    seasonal_reference = (
        monthly.groupby(["month", "depth_bin"], observed=True)["weighted_month_mean"]
        .mean()
        .rename("seasonal_reference")
        .reset_index()
    )
    monthly = monthly.merge(
        seasonal_reference, on=["month", "depth_bin"], how="left", validate="many_to_one"
    )
    monthly["monthly_anomaly"] = (
        monthly["weighted_month_mean"] - monthly["seasonal_reference"]
    )

    annual_rows = []
    for (year, depth_bin), group in monthly.groupby(
        ["year", "depth_bin"], observed=True
    ):
        month_count = int(group["month"].nunique())
        annual_rows.append(
            {
                "year": int(year),
                "depth_bin": depth_bin,
                "annual_anomaly": float(group["monthly_anomaly"].mean()),
                "month_count": month_count,
                "sample_count": int(group["sample_count"].sum()),
                "sum_monthly_effective_n": float(
                    group["effective_sample_size"].sum()
                ),
                "source_count": int(
                    work.loc[
                        (work["year"] == year) & (work["depth_bin"] == depth_bin),
                        "source",
                    ].nunique()
                ),
                "coverage_adequate": month_count >= minimum_months,
            }
        )
    return pd.DataFrame(annual_rows)


def depth_conditioned_correlations(
    observations: pd.DataFrame,
    *,
    response: str = "nox_mmol_m3",
    predictors: tuple[str, ...] = (
        "temperature_c",
        "oxygen_mmol_m3",
        "silicate_mmol_m3",
        "ammonium_mmol_m3",
        "phosphate_mmol_m3",
    ),
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
    minimum_pairs: int = 10,
) -> pd.DataFrame:
    """Calculate Spearman relationships separately within each depth bin."""

    work = add_depth_bins(collapse_sample_replicates(observations), depth_edges_m)
    rows = []
    for depth_bin, depth_group in work.groupby("depth_bin", observed=True):
        for predictor in predictors:
            paired = depth_group[[response, predictor, "source"]].dropna()
            if len(paired) < minimum_pairs:
                continue
            statistic, p_value = spearmanr(paired[response], paired[predictor])
            rows.append(
                {
                    "depth_bin": depth_bin,
                    "predictor": predictor,
                    "pair_count": len(paired),
                    "source_count": paired["source"].nunique(),
                    "spearman_rho": statistic,
                    "p_value": p_value,
                }
            )
    return pd.DataFrame(rows)


def _horizontal_point_weights_km(longitude, latitude) -> np.ndarray:
    """Approximate along-edge width represented by each boundary point."""

    xyz = _unit_sphere_xyz(longitude, latitude)
    chord = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    segments = 6371.0088 * 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
    weights = np.zeros(len(longitude), dtype=float)
    if len(weights) == 1:
        weights[0] = 1.0
        return weights
    weights[0] = segments[0] / 2.0
    weights[-1] = segments[-1] / 2.0
    if len(weights) > 2:
        weights[1:-1] = (segments[:-1] + segments[1:]) / 2.0
    return weights


def model_boundary_depth_climatology(
    boundary_path: str | Path,
    grid_path: str | Path,
    *,
    tracer: str,
    side: str,
    depth_edges_m: np.ndarray = DEFAULT_DEPTH_EDGES_M,
    field_values: np.ndarray | None = None,
) -> pd.DataFrame:
    """Area-weight a ROMS boundary tracer into monthly physical-depth bins.

    ``field_values`` may supply an in-memory field with the same shape and
    time/layer ordering as the selected boundary variable.
    """

    if side not in {"west", "east", "south"}:
        raise ValueError("side must be 'west', 'east', or 'south'")
    variable_name = f"{tracer}_{side}"
    edge_indexer = {
        "west": {"xi_rho": 0},
        "east": {"xi_rho": -1},
        "south": {"eta_rho": 0},
    }[side]

    with xr.open_dataset(boundary_path) as boundary, xr.open_dataset(grid_path) as grid:
        if variable_name not in boundary:
            raise KeyError(f"{variable_name!r} is not present in {boundary_path}")
        variable = boundary[variable_name]
        supplied_values = None if field_values is None else np.asarray(field_values, dtype=float)
        if supplied_values is not None and supplied_values.shape != variable.shape:
            raise ValueError(
                f"field_values has shape {supplied_values.shape}; expected {variable.shape}"
            )
        time_name = variable.dims[0]
        time = boundary[time_name]
        year_values = time.dt.year.values.astype(int)
        unique_years, counts = np.unique(year_values, return_counts=True)
        full_years = unique_years[counts >= 12]
        if len(full_years) == 0:
            raise ValueError(f"No complete 12-month year in {boundary_path}")
        nominal_year = int(full_years[np.argmax(counts[counts >= 12])])

        h = grid["h"].isel(edge_indexer).values.astype(float)
        wet = grid["mask_rho"].isel(edge_indexer).values.astype(bool)
        longitude = grid["lon_rho"].isel(edge_indexer).values.astype(float)
        latitude = grid["lat_rho"].isel(edge_indexer).values.astype(float)
        horizontal_weight = _horizontal_point_weights_km(longitude, latitude)

        if int(boundary["Vtransform"]) != 2:
            raise NotImplementedError("Only ROMS Vtransform=2 is supported")
        hc = float(boundary["hc"])
        s_w = boundary["s_w"].values[:, None]
        Cs_w = boundary["Cs_w"].values[:, None]
        h2 = h[None, :]
        z0_w = (hc * s_w + h2 * Cs_w) / (hc + h2)
        depth_w = -(h2 * z0_w)
        layer_bottom = depth_w[:-1, :]
        layer_top = depth_w[1:, :]

        rows = []
        labels = depth_bin_labels(np.asarray(depth_edges_m, dtype=float))
        for month in range(1, 13):
            match = np.flatnonzero(
                (time.dt.year.values == nominal_year) & (time.dt.month.values == month)
            )
            if len(match) != 1:
                raise ValueError(
                    f"Expected one {nominal_year}-{month:02d} record in {boundary_path}, found {len(match)}"
                )
            values = (
                variable.isel({time_name: int(match[0])}).values.astype(float)
                if supplied_values is None
                else supplied_values[int(match[0])]
            )
            for lower, upper, label in zip(depth_edges_m[:-1], depth_edges_m[1:], labels):
                overlap = np.maximum(
                    0.0,
                    np.minimum(layer_bottom, upper) - np.maximum(layer_top, lower),
                )
                weights = overlap * horizontal_weight[None, :]
                valid = wet[None, :] & np.isfinite(values) & (weights > 0)
                selected_weights = np.where(valid, weights, 0.0)
                weight_sum = selected_weights.sum()
                if weight_sum == 0:
                    mean = np.nan
                    standard_deviation = np.nan
                else:
                    mean = np.sum(selected_weights * np.where(valid, values, 0.0)) / weight_sum
                    variance = np.sum(
                        selected_weights * np.where(valid, (values - mean) ** 2, 0.0)
                    ) / weight_sum
                    standard_deviation = np.sqrt(variance)
                rows.append(
                    {
                        "tracer": tracer,
                        "boundary": side,
                        "month": month,
                        "depth_bin": label,
                        "model_mean": mean,
                        "model_standard_deviation": standard_deviation,
                        "cross_section_weight_km_m": weight_sum,
                        "contributing_cells": int(valid.sum()),
                    }
                )
    return pd.DataFrame(rows)


def cyclic_interpolate_monthly(
    climatology: pd.DataFrame,
    *,
    value_column: str,
    group_column: str = "depth_bin",
) -> pd.DataFrame:
    """Fill missing months by periodic linear interpolation across year boundaries."""

    rows = []
    for group_value, group in climatology.groupby(group_column, observed=True):
        complete = pd.DataFrame({"month": np.arange(1, 13, dtype=int)})
        complete = complete.merge(group, on="month", how="left")
        complete[group_column] = group_value
        values = complete[value_column].to_numpy(dtype=float)
        observed = np.isfinite(values)
        interpolated = values.copy()
        if observed.sum() >= 2:
            known_x = np.flatnonzero(observed).astype(float)
            known_y = values[observed]
            extended_x = np.concatenate((known_x - 12.0, known_x, known_x + 12.0))
            extended_y = np.tile(known_y, 3)
            missing_x = np.flatnonzero(~observed).astype(float)
            interpolated[~observed] = np.interp(missing_x, extended_x, extended_y)
        complete[value_column] = interpolated
        complete["month_observed"] = observed
        complete["month_interpolated"] = ~observed & np.isfinite(interpolated)
        rows.append(complete)
    if not rows:
        return climatology.copy()
    return pd.concat(rows, ignore_index=True)


def sampling_location_maximum_nox(
    observations: pd.DataFrame,
    *,
    coordinate_decimals: int = 4,
) -> pd.DataFrame:
    """Summarize each rounded sampling location by maximum NOx across depths."""

    selected = observations.dropna(
        subset=["longitude", "latitude", "nox_mmol_m3"]
    ).copy()
    selected["longitude_key"] = selected["longitude"].round(coordinate_decimals)
    selected["latitude_key"] = selected["latitude"].round(coordinate_decimals)
    summary = (
        selected.groupby(["longitude_key", "latitude_key"], observed=True)
        .agg(
            longitude=("longitude", "mean"),
            latitude=("latitude", "mean"),
            maximum_nox_mmol_m3=("nox_mmol_m3", "max"),
            minimum_depth_m=("depth_m", "min"),
            maximum_depth_m=("depth_m", "max"),
            sample_count=("nox_mmol_m3", "size"),
            source_count=("source", "nunique"),
            sources=("source", lambda values: ", ".join(sorted(set(values)))),
        )
        .reset_index(drop=True)
    )
    return summary
