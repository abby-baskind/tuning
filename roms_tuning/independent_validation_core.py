#!/usr/bin/env python3
"""Readable data preparation and matching for independent model validation.

This module contains scientific calculations and no plotting.  Intermediate
tables deliberately retain source values, matching choices, and exclusion
reasons so that every result can be audited outside Python.
"""

from __future__ import annotations

import calendar
import json
import math
import re
import tomllib
from dataclasses import dataclass
from datetime import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr


MODEL_INTERVAL = pd.Timedelta(minutes=30)


@dataclass(frozen=True)
class RunFile:
    """One annual station file belonging to a model run family."""

    year: int
    path: Path


@dataclass(frozen=True)
class ModelStation:
    """A named station resolved from a ROMS station-definition file."""

    index: int
    name: str
    latitude: float
    longitude: float
    bathymetry_m: float


@dataclass(frozen=True)
class VariableComparison:
    """One observed variable and its corresponding model variable."""

    key: str
    label: str
    observation_column: str
    model_variable: str
    units: str
    category: str


NBC_COMPARISONS = (
    VariableComparison("temperature", "Temperature", "observed_temperature", "temp", "°C", "hydrography"),
    VariableComparison("salinity", "Salinity", "observed_salinity", "salt", "PSU", "hydrography"),
    VariableComparison("nox", "NO₃+NO₂ vs NO₃", "observed_nox", "NO3", "mmol N m⁻³", "nutrient"),
    VariableComparison("nitrate", "NO₃ vs NO₃", "observed_nitrate", "NO3", "mmol N m⁻³", "nutrient"),
    VariableComparison("ammonia", "NH₃ vs NH₄", "observed_ammonia", "NH4", "mmol N m⁻³", "nutrient"),
    VariableComparison("phosphate", "Phosphate", "observed_phosphate", "PO4", "mmol P m⁻³", "nutrient"),
    VariableComparison("silicate", "Silicate", "observed_silicate", "SiOH4", "mmol Si m⁻³", "nutrient"),
    VariableComparison("chlorophyll", "Chlorophyll-a", "observed_chlorophyll", "total_chlorophyll", "µg L⁻¹", "chlorophyll"),
)

NBC_CONVERSION_COLUMNS = (
    ("NO3+NO2", "NO3+NO2 (ppb-N)", "NO3+NO2 (mmolN m-3)", "nitrogen"),
    ("Nitrite", "Nitrite (ppb-N)", "Nitrite (mmolN m-3)", "nitrogen"),
    ("NH3", "NH3 (ppb-N)", "NH3 (mmolN m-3)", "nitrogen"),
    ("Orthophosphate", "Ortho-Phosphate (ppb-P)", "Orthophosphate (mmolP m-3)", "phosphorus"),
    ("Silicate", "Silicate (ppb-Si)", "Silicate (mmolSi m-3)", "silicon"),
)


def load_config(path: str | Path) -> dict:
    """Read the validation TOML file."""

    with Path(path).open("rb") as handle:
        return tomllib.load(handle)


def safe_name(value: str) -> str:
    """Return a filesystem-safe representation of a label."""

    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")
    return cleaned or "unnamed"


def discover_run_family(run_name: str, model_root: str | Path) -> list[RunFile]:
    """Find annual ``ocean_sta`` files for an exact run-family name.

    The explicit year suffix prevents similarly named runs such as
    ``OPTUNA_66_CONTROL`` from entering the family accidentally.
    """

    root = Path(model_root)
    pattern = re.compile(rf"^ocean_sta_{re.escape(run_name)}_(\d{{4}})\.nc$")
    found: list[RunFile] = []
    for path in root.glob(f"ocean_sta_{run_name}_*.nc"):
        match = pattern.match(path.name)
        if match:
            found.append(RunFile(year=int(match.group(1)), path=path))
    found.sort(key=lambda item: item.year)
    if not found:
        raise FileNotFoundError(
            f"No annual station files found for run {run_name!r} beneath {root}"
        )
    years = [item.year for item in found]
    if len(years) != len(set(years)):
        raise ValueError(f"Run family contains duplicate annual files: {years}")
    return found


def _utc_time_index(dataset: xr.Dataset) -> pd.DatetimeIndex:
    """Return a timezone-aware UTC index from a decoded ROMS time coordinate."""

    if "ocean_time" not in dataset:
        raise KeyError("Station file has no ocean_time coordinate")
    decoded = pd.DatetimeIndex(dataset["ocean_time"].values)
    if decoded.tz is None:
        return decoded.tz_localize("UTC")
    return decoded.tz_convert("UTC")


def validate_annual_time_axis(run_file: RunFile, interval: pd.Timedelta = MODEL_INTERVAL) -> dict:
    """Require one complete UTC model year with an inclusive end point."""

    with xr.open_dataset(run_file.path) as dataset:
        times = _utc_time_index(dataset)
    expected_start = pd.Timestamp(year=run_file.year, month=1, day=1, tz="UTC")
    expected_end = pd.Timestamp(year=run_file.year + 1, month=1, day=1, tz="UTC")
    expected_steps = int((expected_end - expected_start) / interval) + 1
    if len(times) != expected_steps:
        raise ValueError(
            f"{run_file.path.name}: expected {expected_steps} timestamps for a complete "
            f"{run_file.year} run; found {len(times)}"
        )
    if times[0] != expected_start or times[-1] != expected_end:
        raise ValueError(
            f"{run_file.path.name}: expected coverage {expected_start} through "
            f"{expected_end}; found {times[0]} through {times[-1]}"
        )
    differences = times[1:] - times[:-1]
    if not np.all(differences == interval):
        bad = np.flatnonzero(differences != interval)
        raise ValueError(
            f"{run_file.path.name}: time axis is not uniformly {interval}; "
            f"first bad interval begins at index {int(bad[0])}"
        )
    return {
        "year": run_file.year,
        "path": str(run_file.path),
        "first_time_utc": times[0].isoformat(),
        "last_time_utc": times[-1].isoformat(),
        "timestamp_count": len(times),
        "interval_minutes": interval.total_seconds() / 60,
        "status": "complete",
    }


def validate_run_family_time_axes(run_files: Sequence[RunFile]) -> pd.DataFrame:
    """Validate every annual file and continuity between adjacent years."""

    rows = [validate_annual_time_axis(run_file) for run_file in run_files]
    for earlier, later in zip(run_files, run_files[1:]):
        if later.year != earlier.year + 1:
            raise ValueError(
                f"Run family is missing a continuation year between {earlier.year} "
                f"and {later.year}"
            )
    return pd.DataFrame(rows)


def station_definition_path(dataset: xr.Dataset, station_definition_root: str | Path) -> Path:
    """Resolve the station-definition file named in NetCDF global metadata."""

    if "spos_file" not in dataset.attrs:
        raise KeyError("Station file does not record the spos_file global attribute")
    path = Path(station_definition_root) / Path(dataset.attrs["spos_file"]).name
    if not path.is_file():
        raise FileNotFoundError(f"Station-definition file does not exist: {path}")
    return path


def parse_station_names(path: str | Path) -> list[str]:
    """Parse station comments in the same order as ROMS station records."""

    names: list[str] = []
    inside_station_list = False
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("POS"):
            inside_station_list = True
            continue
        if not inside_station_list:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("!") or "!" not in line:
            continue
        values_text, comment = line.split("!", maxsplit=1)
        values = values_text.split()
        if len(values) < 4:
            continue
        try:
            float(values[2])
            float(values[3])
        except ValueError:
            continue
        names.append(" ".join(comment.split()))
    return names


def load_model_stations(dataset: xr.Dataset, definition_path: str | Path) -> dict[str, ModelStation]:
    """Join station comments to coordinates and bathymetry in a station file."""

    required = {"lat_rho", "lon_rho", "h"}
    missing = required - set(dataset.variables)
    if missing:
        raise KeyError(f"Station file is missing station metadata: {sorted(missing)}")
    names = parse_station_names(definition_path)
    station_count = dataset.sizes.get("station", 0)
    if len(names) != station_count:
        raise ValueError(
            f"Station definition contains {len(names)} records but NetCDF contains "
            f"{station_count} stations"
        )
    stations: dict[str, ModelStation] = {}
    for index, name in enumerate(names):
        if name in stations:
            raise ValueError(f"Station name occurs more than once: {name!r}")
        stations[name] = ModelStation(
            index=index,
            name=name,
            latitude=float(dataset["lat_rho"].values[index]),
            longitude=float(dataset["lon_rho"].values[index]),
            bathymetry_m=float(dataset["h"].values[index]),
        )
    return stations


def resolve_run_stations(
    first_run_file: RunFile,
    station_definition_root: str | Path,
) -> tuple[dict[str, ModelStation], Path]:
    """Resolve all named stations from the first annual file."""

    with xr.open_dataset(first_run_file.path, decode_times=False) as dataset:
        definition = station_definition_path(dataset, station_definition_root)
        stations = load_model_stations(dataset, definition)
    return stations, definition


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two latitude/longitude points."""

    radius_km = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = phi2 - phi1
    delta_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    return 2 * radius_km * math.asin(math.sqrt(a))


def calculate_metrics(model: Iterable[float], observation: Iterable[float]) -> dict[str, float | int | str]:
    """Calculate paired dimensional and normalized target statistics."""

    model_values = np.asarray(list(model), dtype=float)
    observation_values = np.asarray(list(observation), dtype=float)
    if model_values.shape != observation_values.shape:
        raise ValueError("Model and observation arrays must have the same shape")
    valid = np.isfinite(model_values) & np.isfinite(observation_values)
    model_values = model_values[valid]
    observation_values = observation_values[valid]
    n = len(model_values)
    result: dict[str, float | int | str] = {
        "n": n,
        "status": "calculated",
        "mean_model": np.nan,
        "mean_observation": np.nan,
        "median_model": np.nan,
        "median_observation": np.nan,
        "bias": np.nan,
        "mae": np.nan,
        "rmse": np.nan,
        "correlation": np.nan,
        "observation_std": np.nan,
        "normalized_bias": np.nan,
        "normalized_centered_rmse": np.nan,
        "target_x": np.nan,
        "normalized_rmse": np.nan,
    }
    if n == 0:
        result["status"] = "no_valid_pairs"
        return result
    residual = model_values - observation_values
    mean_model = float(model_values.mean())
    mean_observation = float(observation_values.mean())
    bias = float(residual.mean())
    centered_residual = (
        (model_values - mean_model) - (observation_values - mean_observation)
    )
    rmse = float(np.sqrt(np.mean(residual**2)))
    centered_rmse = float(np.sqrt(np.mean(centered_residual**2)))
    observation_std = float(np.std(observation_values, ddof=0))
    model_std = float(np.std(model_values, ddof=0))
    result.update(
        {
            "mean_model": mean_model,
            "mean_observation": mean_observation,
            "median_model": float(np.median(model_values)),
            "median_observation": float(np.median(observation_values)),
            "bias": bias,
            "mae": float(np.mean(np.abs(residual))),
            "rmse": rmse,
            "observation_std": observation_std,
        }
    )
    if n > 1 and model_std > 0 and observation_std > 0:
        result["correlation"] = float(np.corrcoef(model_values, observation_values)[0, 1])
    if observation_std <= 0 or not np.isfinite(observation_std):
        result["status"] = "nonpositive_observation_std"
        return result
    normalized_bias = bias / observation_std
    normalized_centered_rmse = centered_rmse / observation_std
    sign = 1.0 if model_std >= observation_std else -1.0
    result.update(
        {
            "normalized_bias": normalized_bias,
            "normalized_centered_rmse": normalized_centered_rmse,
            "target_x": sign * normalized_centered_rmse,
            "normalized_rmse": rmse / observation_std,
        }
    )
    return result


def weighted_median(values: Iterable[float], weights: Iterable[float]) -> float:
    """Return a finite-value weighted median for replicate-aware summaries."""

    value_array = np.asarray(list(values), dtype=float)
    weight_array = np.asarray(list(weights), dtype=float)
    if value_array.shape != weight_array.shape:
        raise ValueError("Values and weights must have the same shape")
    valid = (
        np.isfinite(value_array)
        & np.isfinite(weight_array)
        & (weight_array > 0)
    )
    value_array = value_array[valid]
    weight_array = weight_array[valid]
    if not len(value_array):
        return np.nan
    order = np.argsort(value_array)
    value_array = value_array[order]
    weight_array = weight_array[order]
    cumulative = np.cumsum(weight_array)
    position = int(np.searchsorted(cumulative, weight_array.sum() / 2, side="left"))
    return float(value_array[position])


def metrics_by_groups(
    matched: pd.DataFrame,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    """Calculate paired metrics for each requested group."""

    rows: list[dict] = []
    if matched.empty:
        return pd.DataFrame()
    for keys, group in matched.groupby(list(group_columns), dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_columns, keys))
        row.update(calculate_metrics(group["model_value"], group["observation_value"]))
        rows.append(row)
    return pd.DataFrame(rows)


def _expected_local_records(date_value: object, timezone: str) -> int:
    """Expected half-hourly records in one DST-aware local calendar day."""

    date_stamp = pd.Timestamp(date_value)
    start = date_stamp.tz_localize(timezone)
    end = (date_stamp + pd.Timedelta(days=1)).tz_localize(timezone)
    return int((end.tz_convert("UTC") - start.tz_convert("UTC")) / MODEL_INTERVAL)


def prepare_chlorophyll_observations(path: str | Path, years: Sequence[int]) -> pd.DataFrame:
    """Load unique daily NBFSMN surface chlorophyll observations."""

    frame = pd.read_csv(path, low_memory=False)
    required = {"date", "site", "Chl [ug/l]", "Lat", "Lon"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"Chlorophyll file is missing columns: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    frame["observation_value"] = pd.to_numeric(frame["Chl [ug/l]"], errors="coerce")
    frame = frame.loc[frame["date"].dt.year.isin(years)].copy()
    frame = frame.loc[frame["observation_value"].notna()].copy()
    duplicates = frame.duplicated(["date", "site"], keep=False)
    if duplicates.any():
        examples = frame.loc[duplicates, ["date", "site"]].head().to_dict("records")
        raise ValueError(f"Chlorophyll file has duplicate site-days: {examples}")
    return frame[["date", "site", "Lat", "Lon", "observation_value"]].sort_values(
        ["date", "site"]
    )


def extract_daily_model_chlorophyll(
    run_files: Sequence[RunFile],
    site_to_station: Mapping[str, ModelStation],
    timezone: str,
    *,
    include_classes: bool = False,
) -> pd.DataFrame:
    """Calculate complete local-day means of total surface chlorophyll."""

    pieces: list[pd.DataFrame] = []
    site_names = list(site_to_station)
    station_indices = [site_to_station[site].index for site in site_names]
    required = {"chlorophyll1", "chlorophyll2", "ocean_time"}
    for run_file in run_files:
        with xr.open_dataset(run_file.path) as dataset:
            missing = required - set(dataset.variables)
            if missing:
                raise KeyError(f"{run_file.path.name} is missing {sorted(missing)}")
            selected = dataset[["chlorophyll1", "chlorophyll2"]].isel(
                station=station_indices,
                s_rho=-1,
            )
            selected = selected.transpose("ocean_time", "station").load()
            total = (selected["chlorophyll1"] + selected["chlorophyll2"]).values
            classes = (
                {name: selected[name].values for name in ("chlorophyll1", "chlorophyll2")}
                if include_classes else {}
            )
            times = _utc_time_index(dataset)
        for position, site in enumerate(site_names):
            pieces.append(
                pd.DataFrame(
                    {
                        "time_utc": times,
                        "site": site,
                        "model_value": total[:, position],
                        **{name: values[:, position] for name, values in classes.items()},
                    }
                )
            )
    half_hourly = pd.concat(pieces, ignore_index=True)
    half_hourly = half_hourly.sort_values(["site", "time_utc"])
    # Adjacent annual files include the same UTC boundary endpoint.  Keep one
    # copy so it contributes exactly once to its local calendar day.
    half_hourly = half_hourly.drop_duplicates(["site", "time_utc"], keep="first")
    half_hourly["time_local"] = half_hourly["time_utc"].dt.tz_convert(timezone)
    half_hourly["date"] = half_hourly["time_local"].dt.tz_localize(None).dt.normalize()
    half_hourly["finite"] = np.isfinite(half_hourly["model_value"])
    daily = (
        half_hourly.groupby(["site", "date"], as_index=False)
        .agg(
            model_value=("model_value", "mean"),
            record_count=("model_value", "size"),
            finite_record_count=("finite", "sum"),
            **{name: (name, "mean") for name in classes},
        )
    )
    daily["expected_record_count"] = daily["date"].map(
        lambda value: _expected_local_records(value, timezone)
    )
    daily["complete_local_day"] = (
        daily["record_count"].eq(daily["expected_record_count"])
        & daily["finite_record_count"].eq(daily["expected_record_count"])
    )
    first_local_date = half_hourly["date"].min()
    last_local_date = half_hourly["date"].max()
    daily["outer_boundary_day"] = daily["date"].isin(
        [first_local_date, last_local_date]
    )
    return daily


def match_chlorophyll(
    observations: pd.DataFrame,
    daily_model: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match observed and modeled chlorophyll by site and local date."""

    matched = observations.merge(
        daily_model,
        on=["site", "date"],
        how="left",
        validate="one_to_one",
    )
    matched["year"] = matched["date"].dt.year
    matched["variable_key"] = "chlorophyll"
    matched["variable_label"] = "Chlorophyll"
    matched["units"] = "µg L⁻¹"
    matched["included"] = matched["complete_local_day"].fillna(False)
    matched["exclusion_reason"] = np.where(
        matched["model_value"].isna(),
        "model_day_unavailable",
        np.where(
            matched["included"],
            "included",
            np.where(
                matched["outer_boundary_day"].fillna(False),
                "unsupported_outer_boundary_local_day",
                "incomplete_model_local_day",
            ),
        ),
    )
    fatal = matched.loc[matched["exclusion_reason"].eq("incomplete_model_local_day")]
    if not fatal.empty:
        examples = fatal[["date", "site", "exclusion_reason"]].head().to_dict("records")
        raise ValueError(
            "Chlorophyll observations require an internally incomplete model day; "
            f"examples: {examples}"
        )
    included = matched.loc[matched["included"]].copy()
    excluded = matched.loc[~matched["included"]].copy()
    return included, excluded


def prepare_nbc_observations(path: str | Path, years: Sequence[int], atomic_weights: Mapping[str, float]) -> pd.DataFrame:
    """Load NBC observations and recalculate elemental units from raw ppb."""

    frame = pd.read_csv(path, low_memory=False)
    frame["collection_datetime_local_naive"] = pd.to_datetime(
        frame["Collection Date"].astype(str) + " " + frame["Collection Time"].astype(str),
        errors="coerce",
    )
    frame = frame.loc[frame["collection_datetime_local_naive"].dt.year.isin(years)].copy()
    nitrogen = float(atomic_weights["nitrogen"])
    phosphorus = float(atomic_weights["phosphorus"])
    silicon = float(atomic_weights["silicon"])
    nox_ppb = pd.to_numeric(frame["NO3+NO2 (ppb-N)"], errors="coerce")
    nitrite_ppb = pd.to_numeric(frame["Nitrite (ppb-N)"], errors="coerce")
    frame["observed_nox"] = nox_ppb / nitrogen
    frame["observed_nitrate"] = (nox_ppb - nitrite_ppb) / nitrogen
    frame["observed_ammonia"] = pd.to_numeric(frame["NH3 (ppb-N)"], errors="coerce") / nitrogen
    frame["observed_phosphate"] = (
        pd.to_numeric(frame["Ortho-Phosphate (ppb-P)"], errors="coerce") / phosphorus
    )
    frame["observed_silicate"] = (
        pd.to_numeric(frame["Silicate (ppb-Si)"], errors="coerce") / silicon
    )
    frame["observed_temperature"] = pd.to_numeric(frame["Temp (°C)"], errors="coerce")
    frame["observed_salinity"] = pd.to_numeric(frame["Salinity (ppt)"], errors="coerce")
    frame["observed_chlorophyll"] = pd.to_numeric(frame["Chl a (ug/L)"], errors="coerce")
    frame["observation_depth_m"] = pd.to_numeric(frame["Depth (meters)"], errors="coerce")
    frame["observation_latitude"] = pd.to_numeric(frame["Lat"], errors="coerce")
    frame["observation_longitude"] = pd.to_numeric(frame["Lon"], errors="coerce")
    frame["source_row"] = frame.index
    return frame


def audit_nbc_unit_conversions(
    path: str | Path,
    atomic_weights: Mapping[str, float],
) -> pd.DataFrame:
    """Compare supplied converted NBC columns with transparent recalculation.

    The raw elemental ppb columns remain authoritative.  This audit does not
    alter or reject observations; it records the exact numerical consequence
    of using the configured modern atomic weights.
    """

    source = pd.read_csv(path, low_memory=False)
    rows: list[dict] = []
    for analyte, raw_column, converted_column, element in NBC_CONVERSION_COLUMNS:
        if raw_column not in source or converted_column not in source:
            raise KeyError(
                f"NBC conversion audit requires {raw_column!r} and {converted_column!r}"
            )
        raw = pd.to_numeric(source[raw_column], errors="coerce")
        supplied = pd.to_numeric(source[converted_column], errors="coerce")
        paired = raw.notna() & supplied.notna()
        configured_weight = float(atomic_weights[element])
        recalculated = raw / configured_weight
        difference = supplied - recalculated
        nonzero = paired & supplied.ne(0)
        inferred = raw.loc[nonzero] / supplied.loc[nonzero]
        relative = difference.abs() / recalculated.abs().replace(0, np.nan)
        rows.append(
            {
                "analyte": analyte,
                "raw_column": raw_column,
                "supplied_converted_column": converted_column,
                "element": element,
                "configured_atomic_weight": configured_weight,
                "inferred_supplied_atomic_weight_median": inferred.median(),
                "paired_value_count": int(paired.sum()),
                "raw_only_count": int((raw.notna() & supplied.isna()).sum()),
                "converted_only_count": int((raw.isna() & supplied.notna()).sum()),
                "maximum_absolute_difference": difference.loc[paired].abs().max(),
                "maximum_relative_difference": relative.loc[paired].max(),
                "recalculation_policy": "analysis uses raw ppb divided by configured atomic weight",
            }
        )
    return pd.DataFrame(rows)


def localize_observation_times(frame: pd.DataFrame, timezone: str) -> pd.Series:
    """Localize naive Eastern clock times and convert them to UTC."""

    localized = frame["collection_datetime_local_naive"].dt.tz_localize(
        timezone,
        ambiguous="raise",
        nonexistent="raise",
    )
    return localized.dt.tz_convert("UTC")


def nearest_time_indices(
    model_times: pd.DatetimeIndex,
    observation_times: pd.DatetimeIndex,
    maximum_difference: pd.Timedelta,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find nearest model indices, choosing the earlier value for exact ties."""

    model_ns = model_times.asi8
    observation_ns = observation_times.asi8
    insertion = np.searchsorted(model_ns, observation_ns, side="left")
    earlier = np.clip(insertion - 1, 0, len(model_ns) - 1)
    later = np.clip(insertion, 0, len(model_ns) - 1)
    earlier_difference = np.abs(observation_ns - model_ns[earlier])
    later_difference = np.abs(model_ns[later] - observation_ns)
    choose_later = later_difference < earlier_difference
    selected = np.where(choose_later, later, earlier)
    signed_difference_ns = model_ns[selected] - observation_ns
    accepted = np.abs(signed_difference_ns) <= maximum_difference.value
    return selected, signed_difference_ns / 60_000_000_000, accepted


def sigma_depths_below_surface(dataset: xr.Dataset, time_index: int, station_index: int) -> tuple[np.ndarray, float]:
    """Calculate positive depths below the instantaneous free surface."""

    required = {"s_rho", "Cs_r", "hc", "h", "zeta", "Vtransform"}
    missing = required - set(dataset.variables)
    if missing:
        raise KeyError(f"Station file is missing vertical-coordinate variables: {sorted(missing)}")
    s_rho = np.asarray(dataset["s_rho"].values, dtype=float)
    cs_r = np.asarray(dataset["Cs_r"].values, dtype=float)
    hc = float(dataset["hc"].values)
    h = float(dataset["h"].isel(station=station_index).values)
    zeta = float(dataset["zeta"].isel(ocean_time=time_index, station=station_index).values)
    transform = int(dataset["Vtransform"].values)
    if transform == 2:
        z0 = (hc * s_rho + h * cs_r) / (hc + h)
        z = zeta + (zeta + h) * z0
    elif transform == 1:
        z0 = hc * s_rho + (h - hc) * cs_r
        z = z0 + zeta * (1 + z0 / h)
    else:
        raise ValueError(f"Unsupported ROMS Vtransform={transform}")
    depth_below_surface = zeta - z
    instantaneous_water_depth = h + zeta
    return depth_below_surface, instantaneous_water_depth


def interpolate_profile_to_observation_depth(
    model_depths_m: Sequence[float],
    model_values: Sequence[float],
    observation_depth_m: float,
    water_depth_m: float,
    below_seabed_tolerance_m: float,
) -> dict[str, float | str | bool]:
    """Apply the agreed surface, interpolation, bottom, and seabed rules."""

    result: dict[str, float | str | bool] = {
        "model_value": np.nan,
        "depth_match_method": "excluded",
        "depth_included": False,
        "upper_bracket_depth_m": np.nan,
        "lower_bracket_depth_m": np.nan,
        "distance_below_seabed_m": np.nan,
    }
    if not np.isfinite(observation_depth_m):
        result["depth_exclusion_reason"] = "missing_observation_depth"
        return result
    depths = np.asarray(model_depths_m, dtype=float)
    values = np.asarray(model_values, dtype=float)
    order = np.argsort(depths)
    depths = depths[order]
    values = values[order]
    if not np.all(np.isfinite(depths)):
        result["depth_exclusion_reason"] = "nonfinite_model_depth"
        return result
    below_seabed = observation_depth_m - water_depth_m
    result["distance_below_seabed_m"] = max(0.0, float(below_seabed))
    if below_seabed > below_seabed_tolerance_m:
        result["depth_exclusion_reason"] = "observation_below_model_bottom"
        return result
    if observation_depth_m <= depths[0]:
        value = values[0]
        method = "surface_clamped"
        upper = lower = depths[0]
    elif observation_depth_m >= depths[-1]:
        value = values[-1]
        method = "bottom_clamped"
        upper = lower = depths[-1]
    else:
        lower_position = int(np.searchsorted(depths, observation_depth_m, side="right"))
        upper_position = lower_position - 1
        upper = depths[upper_position]
        lower = depths[lower_position]
        upper_value = values[upper_position]
        lower_value = values[lower_position]
        fraction = (observation_depth_m - upper) / (lower - upper)
        value = upper_value + fraction * (lower_value - upper_value)
        method = "vertically_interpolated"
    result.update(
        {
            "model_value": float(value),
            "depth_match_method": method,
            "depth_included": bool(np.isfinite(value)),
            "upper_bracket_depth_m": float(upper),
            "lower_bracket_depth_m": float(lower),
            "depth_exclusion_reason": "included" if np.isfinite(value) else "nonfinite_model_value",
        }
    )
    return result


def build_nbc_station_mapping(
    observations: pd.DataFrame,
    configured: Mapping[str, Mapping[str, str]],
    model_stations: Mapping[str, ModelStation],
) -> pd.DataFrame:
    """Build an explicit, reviewable NBC observation-to-model station map."""

    rows: list[dict] = []
    for observation_name, settings in configured.items():
        model_name = settings["model_station_name"]
        if model_name not in model_stations:
            raise KeyError(f"Configured model station was not found: {model_name!r}")
        model = model_stations[model_name]
        observed = observations.loc[observations["Station"].eq(observation_name)]
        if observed.empty:
            latitude = longitude = np.nan
        else:
            latitude = float(observed["observation_latitude"].median())
            longitude = float(observed["observation_longitude"].median())
        distance = (
            haversine_km(latitude, longitude, model.latitude, model.longitude)
            if np.isfinite(latitude) and np.isfinite(longitude)
            else np.nan
        )
        rows.append(
            {
                "observation_station": observation_name,
                "model_station_name": model.name,
                "model_station_index": model.index,
                "match_class": settings["match_class"],
                "observation_latitude": latitude,
                "observation_longitude": longitude,
                "model_latitude": model.latitude,
                "model_longitude": model.longitude,
                "horizontal_distance_km": distance,
                "model_bathymetry_m": model.bathymetry_m,
            }
        )
    return pd.DataFrame(rows)


def match_nbc_observations(
    observations: pd.DataFrame,
    run_files: Sequence[RunFile],
    station_mapping: pd.DataFrame,
    comparisons: Sequence[VariableComparison],
    timezone: str,
    maximum_time_difference: pd.Timedelta,
    below_seabed_tolerance_m: float,
    *,
    include_chlorophyll_classes: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match NBC samples in time and interpolate model profiles in depth."""

    mapping_lookup = station_mapping.set_index("observation_station").to_dict("index")
    selected_observations = observations.loc[
        observations["Station"].isin(mapping_lookup)
    ].copy()
    selected_observations["observation_time_utc"] = localize_observation_times(
        selected_observations, timezone
    )
    selected_observations["year"] = selected_observations[
        "collection_datetime_local_naive"
    ].dt.year
    matched_rows: list[dict] = []
    qc_rows: list[dict] = []
    required_model_variables = {
        comparison.model_variable
        for comparison in comparisons
        if comparison.model_variable != "total_chlorophyll"
    } | {"chlorophyll1", "chlorophyll2", "zeta"}

    for run_file in run_files:
        annual = selected_observations.loc[selected_observations["year"].eq(run_file.year)]
        if annual.empty:
            continue
        with xr.open_dataset(run_file.path) as dataset:
            missing = required_model_variables - set(dataset.variables)
            if missing:
                raise KeyError(f"{run_file.path.name} is missing {sorted(missing)}")
            model_times = _utc_time_index(dataset)
            observation_times = pd.DatetimeIndex(annual["observation_time_utc"])
            time_indices, time_offsets, time_accepted = nearest_time_indices(
                model_times, observation_times, maximum_time_difference
            )
            for observation_position, (_, observation) in enumerate(annual.iterrows()):
                mapping = mapping_lookup[observation["Station"]]
                common = {
                    "source_row": int(observation["source_row"]),
                    "year": int(run_file.year),
                    "observation_station": observation["Station"],
                    "model_station_name": mapping["model_station_name"],
                    "model_station_index": int(mapping["model_station_index"]),
                    "match_class": mapping["match_class"],
                    "horizontal_distance_km": mapping["horizontal_distance_km"],
                    "observation_time_local": observation["collection_datetime_local_naive"],
                    "observation_time_utc": observation["observation_time_utc"],
                    "model_time_utc": model_times[time_indices[observation_position]],
                    "time_difference_minutes": float(time_offsets[observation_position]),
                    "observation_depth_m": observation["observation_depth_m"],
                }
                if not time_accepted[observation_position]:
                    qc_rows.append({**common, "reason": "model_time_outside_tolerance"})
                    continue
                station_index = int(mapping["model_station_index"])
                time_index = int(time_indices[observation_position])
                depths, water_depth = sigma_depths_below_surface(
                    dataset, time_index, station_index
                )
                for comparison in comparisons:
                    observed_value = observation[comparison.observation_column]
                    if not np.isfinite(observed_value):
                        continue
                    if comparison.key == "nitrate" and observed_value < 0:
                        qc_rows.append(
                            {
                                **common,
                                "variable_key": comparison.key,
                                "observation_value": observed_value,
                                "reason": "negative_derived_nitrate",
                            }
                        )
                        continue
                    selection = {"ocean_time": time_index, "station": station_index}
                    class_profiles = {}
                    if comparison.model_variable == "total_chlorophyll":
                        class_profiles = {
                            name: dataset[name].isel(**selection).values
                            for name in ("chlorophyll1", "chlorophyll2")
                        }
                        profile = class_profiles["chlorophyll1"] + class_profiles["chlorophyll2"]
                    else:
                        profile = dataset[comparison.model_variable].isel(**selection).values
                    depth_match = interpolate_profile_to_observation_depth(
                        depths,
                        profile,
                        float(observation["observation_depth_m"]),
                        water_depth,
                        below_seabed_tolerance_m,
                    )
                    row = {
                        **common,
                        "variable_key": comparison.key,
                        "variable_label": comparison.label,
                        "category": comparison.category,
                        "units": comparison.units,
                        "observation_value": float(observed_value),
                        "instantaneous_model_water_depth_m": water_depth,
                        **depth_match,
                    }
                    if depth_match["depth_included"]:
                        if include_chlorophyll_classes:
                            for name, class_profile in class_profiles.items():
                                row[name] = interpolate_profile_to_observation_depth(
                                    depths, class_profile, float(observation["observation_depth_m"]),
                                    water_depth, below_seabed_tolerance_m,
                                )["model_value"]
                        matched_rows.append(row)
                    else:
                        qc_rows.append({**row, "reason": depth_match["depth_exclusion_reason"]})
    return pd.DataFrame(matched_rows), pd.DataFrame(qc_rows)


def prepare_carbon_observations(path: str | Path, qc: Mapping[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare PLT DIC/TA samples while preserving analytical replicates."""

    source = pd.read_csv(path, low_memory=False)
    source["observation_datetime"] = pd.to_datetime(source["DateTime"], errors="coerce")
    source["replicate_group_id"] = (
        source["observation_datetime"].astype(str)
        + "__depth_"
        + source["Depth [m]"].astype(str)
    )
    group_sizes = source.groupby("replicate_group_id")["Sample Name"].transform("size")
    source["replicate_count"] = group_sizes
    source["replicate_weight"] = 1.0 / group_sizes
    long_rows: list[dict] = []
    qc_rows: list[dict] = []
    definitions = (
        ("DIC", "DIC [uM]", "DIC Temperature [C]", float(qc["maximum_dic_umol_l"])),
        ("TA", "TA [uM]", "TA Temperature [C]", float(qc["maximum_ta_umol_l"])),
    )
    for source_row, row in source.iterrows():
        depth_label = "Surface" if row["Depth [m]"] == 0 else "Bottom" if row["Depth [m]"] == 7 else "Unknown"
        for variable, value_column, temperature_column, maximum in definitions:
            value = pd.to_numeric(pd.Series([row[value_column]]), errors="coerce").iloc[0]
            measurement_temperature = pd.to_numeric(
                pd.Series([row[temperature_column]]), errors="coerce"
            ).iloc[0]
            reason = "included"
            if pd.isna(row["observation_datetime"]):
                reason = "missing_observation_date"
            elif depth_label == "Unknown":
                reason = "unsupported_depth_label"
            elif not np.isfinite(value):
                reason = "missing_value"
            elif value > maximum:
                reason = "value_above_qc_maximum"
            elif np.isfinite(measurement_temperature) and measurement_temperature > float(qc["maximum_temperature_c"]):
                reason = "measurement_temperature_above_qc_maximum"
            record = {
                "source_row": source_row,
                "sample_name": row["Sample Name"],
                "observation_datetime": row["observation_datetime"],
                "observation_year": row["observation_datetime"].year if pd.notna(row["observation_datetime"]) else np.nan,
                "depth_label": depth_label,
                "source_depth_m": row["Depth [m]"],
                "variable_key": variable.lower(),
                "variable_label": variable,
                "observation_value": value,
                "units": "µmol L⁻¹",
                "measurement_temperature_c": measurement_temperature,
                "replicate_group_id": row["replicate_group_id"],
                "replicate_count": int(row["replicate_count"]),
                "replicate_weight": float(row["replicate_weight"]),
                "possible_duplicate": bool(row["possible_duplicate"]),
                "source_complete": bool(row["COMPLETE"]),
                "primary_summary_included": not (
                    bool(row["possible_duplicate"]) and not bool(row["COMPLETE"])
                ),
                "included": reason == "included",
                "reason": reason,
            }
            if reason == "included":
                long_rows.append(record)
            else:
                qc_rows.append(record)
    return pd.DataFrame(long_rows), pd.DataFrame(qc_rows)


def extract_plt_carbon_model(
    run_files: Sequence[RunFile],
    station: ModelStation,
    timezone: str,
    sample_time: str,
) -> pd.DataFrame:
    """Extract surface and bottom TIC/alkalinity at one local clock time."""

    desired_time = time.fromisoformat(sample_time)
    rows: list[pd.DataFrame] = []
    for run_file in run_files:
        with xr.open_dataset(run_file.path) as dataset:
            required = {"TIC", "alkalinity"}
            missing = required - set(dataset.variables)
            if missing:
                raise KeyError(f"{run_file.path.name} is missing {sorted(missing)}")
            times_utc = _utc_time_index(dataset)
            times_local = times_utc.tz_convert(timezone)
            positions = np.flatnonzero(
                (times_local.hour == desired_time.hour)
                & (times_local.minute == desired_time.minute)
            )
            if len(positions) not in {365, 366}:
                raise ValueError(
                    f"{run_file.path.name}: expected one {sample_time} local record per day; "
                    f"found {len(positions)}"
                )
            for variable_key, model_name in (("dic", "TIC"), ("ta", "alkalinity")):
                values = dataset[model_name].isel(
                    ocean_time=positions,
                    station=station.index,
                    s_rho=[-1, 0],
                ).load().values
                # The requested order is surface (-1) followed by bottom (0).
                for depth_position, depth_label in enumerate(("Surface", "Bottom")):
                    rows.append(
                        pd.DataFrame(
                            {
                                "model_year": run_file.year,
                                "model_datetime_local": times_local[positions].tz_localize(None),
                                "model_date": times_local[positions].tz_localize(None).normalize(),
                                "depth_label": depth_label,
                                "variable_key": variable_key,
                                "model_value": values[:, depth_position],
                            }
                        )
                    )
    return pd.concat(rows, ignore_index=True)


def _calendar_date_in_year(timestamp: pd.Timestamp, year: int) -> pd.Timestamp | None:
    """Map a month/day to a target year, handling February 29 explicitly."""

    month = timestamp.month
    day = timestamp.day
    if month == 2 and day == 29 and not calendar.isleap(year):
        return None
    return pd.Timestamp(year=year, month=month, day=day)


def match_carbon_seasonal_windows(
    observations: pd.DataFrame,
    model: pd.DataFrame,
    window_days: int,
) -> pd.DataFrame:
    """Compare each recent sample with same-season earlier model values."""

    rows: list[dict] = []
    model_years = sorted(model["model_year"].unique())
    for _, observation in observations.iterrows():
        observation_date = pd.Timestamp(observation["observation_datetime"])
        for model_year in model_years:
            center = _calendar_date_in_year(observation_date, int(model_year))
            if center is None:
                continue
            start = center - pd.Timedelta(days=window_days)
            end = center + pd.Timedelta(days=window_days)
            subset = model.loc[
                model["model_year"].eq(model_year)
                & model["depth_label"].eq(observation["depth_label"])
                & model["variable_key"].eq(observation["variable_key"])
                & model["model_date"].between(start, end)
            ]
            if subset.empty:
                continue
            values = subset["model_value"].dropna().to_numpy(dtype=float)
            if not len(values):
                continue
            model_median = float(np.median(values))
            observed_value = float(observation["observation_value"])
            rows.append(
                {
                    **observation.to_dict(),
                    "model_year": int(model_year),
                    "window_center_date": center,
                    "window_start_date": start,
                    "window_end_date": end,
                    "model_window_count": len(values),
                    "model_window_median": model_median,
                    "model_window_q05": float(np.quantile(values, 0.05)),
                    "model_window_q25": float(np.quantile(values, 0.25)),
                    "model_window_q75": float(np.quantile(values, 0.75)),
                    "model_window_q95": float(np.quantile(values, 0.95)),
                    "cross_era_difference": model_median - observed_value,
                    "cross_era_percent_difference": (
                        100 * (model_median - observed_value) / observed_value
                        if observed_value != 0
                        else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def write_dataframe(frame: pd.DataFrame, path: str | Path) -> None:
    """Write a CSV with parent creation and stable newline behavior."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)


def write_json(value: Mapping, path: str | Path) -> None:
    """Write readable JSON, converting Paths and NumPy scalar values."""

    def fallback(item):
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Cannot serialize {type(item).__name__}")

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, indent=2, default=fallback) + "\n", encoding="utf-8")
