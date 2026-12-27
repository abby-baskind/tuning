"""Shared data plumbing for the marine-boundary dissolved-nutrient notebooks.

Used by:
    notebooks/boundary/marine/MarineBoundaryNutrients_Data.ipynb     (builds/writes boundary files)
    notebooks/boundary/marine/MarineBoundaryNutrientMethods.ipynb    (compares methods)

The notebooks call these functions in roughly this order:

    1. load_all_nutrient_observations(...)
           Loads every observation source (cruises, NES-LTER, GoM, CT-DEEP I2)
           into one table with concentrations in mmol m-3.
           - CT-DEEP is converted with load_ctdeep_i2_nutrients_in_mmol_m3(...).
    2. add_boundary_weights_with_ctdeep_west_only(...)
           Gives every observation a 0-1 weight for each open boundary
           (west, east, south) based on its distance to that boundary.
    3. apply_time_weighting_to_boundary_weights(...)            (optional)
           Down-weights observations from years outside the model period.
    4. share_of_boundary_weight_by_source(...)
           Diagnostic: how much of each boundary's total weight comes from each source.

Extra helpers for the methods notebook:
    add_potential_density_and_spiciness(...)
    load_hurrell_monthly_nao_index(...), load_hurrell_winter_djfm_nao_index(...)

Units: all nutrient concentrations are mmol of the nutrient element per m^3
(numerically the same as umol/L).
"""

from __future__ import annotations

from pathlib import Path

import gsw
import numpy as np
import pandas as pd

from roms_tuning.marine_boundary_analysis import add_boundary_proximity
from roms_tuning.marine_boundary_observations import load_marine_boundary_observations


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# The four dissolved nutrients, as
#   display label: (observation column in mmol m-3, ROMS boundary tracer name)
NUTRIENT_TRACERS = {
    "NOx (as N)": ("nox_mmol_m3", "NO3"),
    "Ammonia (as N)": ("ammonium_mmol_m3", "NH4"),
    "Phosphate (as P)": ("phosphate_mmol_m3", "PO4"),
    "Silicate (as Si)": ("silicate_mmol_m3", "SiOH4"),
}

# The three open boundaries of the OSOM grid.
BOUNDARY_SIDES = ("west", "east", "south")

# Name given to the CT-DEEP rows in the "source" column.
CTDEEP_SOURCE_NAME = "CT-DEEP I2"

# Name the observation loader gives to the Gulf of Maine rows (Townsend et al. 2013;
# the data file and the REBUCK_* setting names still use the name "Rebuck").
REBUCK_SOURCE_NAME = "GoM"

# Where the Rebuck file lives, relative to the project's data_root.
REBUCK_PATH_RELATIVE_TO_DATA_ROOT = Path(
    "openbound_nutrients/Rebuck/Rebuck_GOM_nutrients/RebuckGoMaineNutrients.mat"
)

# CT-DEEP reports mass concentrations. The "basis" says which molecule the mass
# refers to (confirmed by the user): NOx and ammonia are reported as N, DIP as P,
# and silica as SiO2. Dividing mg/L by the molar mass of that basis gives
# mmol of N, P, or Si per litre (1 SiO2 contains 1 Si, so no extra factor).
CTDEEP_ANALYTE_MAP = {
    "NOX_LC": {"column": "nox_mmol_m3", "molar_mass_g_mol": 14.0067, "basis": "NOx as N"},
    "NH_LC": {"column": "ammonium_mmol_m3", "molar_mass_g_mol": 14.0067, "basis": "ammonia as N"},
    "DIP": {"column": "phosphate_mmol_m3", "molar_mass_g_mol": 30.97376, "basis": "DIP as P"},
    "SIO2_LC": {"column": "silicate_mmol_m3", "molar_mass_g_mol": 60.0843, "basis": "silicate as SiO2"},
}

# Density used for ppm -> mg/L when a CT-DEEP sample has no matched CTD hydrography.
FALLBACK_SEAWATER_DENSITY_KG_M3 = 1000.0

# Missing-value code used in the Hurrell NAO text files.
NAO_MISSING_VALUE = -999.0


# ---------------------------------------------------------------------------
# 1. Loading observations
# ---------------------------------------------------------------------------

def convert_ctdeep_reported_concentration_to_mg_per_liter(
    values: pd.Series,
    units: pd.Series,
    density_kg_m3: pd.Series,
) -> pd.Series:
    """Convert CT-DEEP reported values to mg/L.

    - "mg/L" is used as is.
    - "ppm" in water is mg per kg of seawater, so multiply by density (kg/L).
    - "ppb", "ug/L" and "µg/L" are micrograms, so divide by 1000.
    Any other unit becomes NaN so it cannot slip through unconverted.
    """
    values = pd.to_numeric(values, errors="coerce")
    unit_text = pd.Series(units, index=values.index).astype("string").str.strip().str.lower()

    is_mg_per_liter = unit_text.eq("mg/l")
    is_ppm = unit_text.eq("ppm")
    is_micrograms = unit_text.isin(["ppb", "ug/l", "µg/l"])

    result = pd.Series(np.nan, index=values.index, dtype=float)
    result[is_mg_per_liter] = values[is_mg_per_liter]
    result[is_ppm] = values[is_ppm] * density_kg_m3[is_ppm] / 1000.0
    result[is_micrograms] = values[is_micrograms] / 1000.0
    return result


def load_ctdeep_i2_nutrients_in_mmol_m3(ctdeep_csv_path: str | Path) -> pd.DataFrame:
    """Load CT-DEEP station I2 nutrients and convert them to mmol m-3.

    Only results that are numeric, not non-detects, have a date and depth, and
    have a CTD cast matched within the provisional limits are kept.
    Returns one row per analyte result, in the same column layout as the other
    observation sources (the nutrient columns not measured in a row are NaN).
    """
    raw = pd.read_csv(ctdeep_csv_path, low_memory=False)

    # --- Parse the columns we need as numbers / times. ---
    raw["result_value"] = pd.to_numeric(raw["result_value"], errors="coerce")
    raw["nondetect_numeric"] = pd.to_numeric(raw["nondetect_code"], errors="coerce")
    raw["depth_m"] = pd.to_numeric(raw["sample_depth_m"], errors="coerce")
    raw["temperature_c"] = pd.to_numeric(raw["ctd_temperature_c"], errors="coerce")
    raw["practical_salinity"] = pd.to_numeric(raw["ctd_salinity"], errors="coerce")

    # Prefer the CTD position; fall back to the station position.
    ctd_longitude = pd.to_numeric(raw["ctd_longitude"], errors="coerce")
    station_longitude = pd.to_numeric(raw["LonDeg_numeric"], errors="coerce")
    raw["longitude"] = ctd_longitude.fillna(station_longitude)
    ctd_latitude = pd.to_numeric(raw["ctd_latitude"], errors="coerce")
    station_latitude = pd.to_numeric(raw["LatDeg_numeric"], errors="coerce")
    raw["latitude"] = ctd_latitude.fillna(station_latitude)

    # CT-DEEP times are local (US Eastern); convert to UTC like the other sources.
    local_time = pd.to_datetime(raw["sample_datetime"], errors="coerce")
    raw["datetime_utc"] = local_time.dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="NaT"
    ).dt.tz_convert("UTC")

    # --- In-situ density (needed only for ppm -> mg/L). ---
    raw["density_kg_m3"] = FALLBACK_SEAWATER_DENSITY_KG_M3
    has_hydrography = (
        raw["temperature_c"].notna()
        & raw["practical_salinity"].notna()
        & raw["depth_m"].notna()
        & raw["latitude"].notna()
        & raw["longitude"].notna()
    )
    if has_hydrography.any():
        rows = raw[has_hydrography]
        pressure_dbar = gsw.p_from_z(-rows["depth_m"].to_numpy(float), rows["latitude"].to_numpy(float))
        absolute_salinity = gsw.SA_from_SP(
            rows["practical_salinity"].to_numpy(float),
            pressure_dbar,
            rows["longitude"].to_numpy(float),
            rows["latitude"].to_numpy(float),
        )
        raw.loc[has_hydrography, "density_kg_m3"] = gsw.rho_t_exact(
            absolute_salinity, rows["temperature_c"].to_numpy(float), pressure_dbar
        )

    # --- Keep only usable results for the four nutrients. ---
    keep = (
        raw["analyte_code"].isin(CTDEEP_ANALYTE_MAP)
        & raw["ctd_match_status"].eq("within_provisional_limits")
        & raw["nondetect_numeric"].eq(0)
        & raw["result_value"].notna()
        & raw["datetime_utc"].notna()
        & raw["depth_m"].notna()
    )
    selected = raw[keep].copy()

    # --- mg/L -> mmol m-3 (mg/L * 1000 / molar mass = mmol/m3). ---
    mass_mg_per_liter = convert_ctdeep_reported_concentration_to_mg_per_liter(
        selected["result_value"], selected["reported_units"], selected["density_kg_m3"]
    )
    for analyte_code, spec in CTDEEP_ANALYTE_MAP.items():
        selected[spec["column"]] = np.nan
    for analyte_code, spec in CTDEEP_ANALYTE_MAP.items():
        is_this_analyte = selected["analyte_code"].eq(analyte_code)
        selected.loc[is_this_analyte, spec["column"]] = (
            mass_mg_per_liter[is_this_analyte] * 1000.0 / spec["molar_mass_g_mol"]
        )

    # --- Shape it like the other sources. ---
    selected["source"] = CTDEEP_SOURCE_NAME
    selected["cruise_id"] = selected["CruiseName"].astype("string")
    selected["sample_id"] = selected["sample_id"].astype("string")
    selected["station_id"] = "I2"
    selected["observation_type"] = "discrete"
    selected["pressure_dbar"] = np.nan
    selected["density_method"] = "CTD match; TEOS-10 where available"
    selected["ctdeep_analyte_code"] = selected["analyte_code"]

    columns = [
        "source", "cruise_id", "sample_id", "station_id", "observation_type",
        "datetime_utc", "longitude", "latitude", "depth_m", "pressure_dbar",
        "temperature_c", "practical_salinity", "density_kg_m3", "density_method",
        "ctdeep_analyte_code",
    ] + [spec["column"] for spec in CTDEEP_ANALYTE_MAP.values()]
    return selected[columns].reset_index(drop=True)


def load_all_nutrient_observations(
    observation_root: str | Path,
    ctdeep_csv_path: str | Path,
    rebuck_mat_path: str | Path | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load every nutrient observation source into one table.

    Sources: the cruise files and NES-LTER (via the existing project loader),
    Rebuck (if rebuck_mat_path is given; flag-0 values only), and CT-DEEP I2.
    Rows without a time, position or depth are dropped, because they cannot be
    placed in a month, depth bin or distance-to-boundary.

    Returns (observations, source_inventory).
    """
    observations, inventory = load_marine_boundary_observations(
        observation_root, rebuck_path=rebuck_mat_path
    )
    ctdeep = load_ctdeep_i2_nutrients_in_mmol_m3(ctdeep_csv_path)
    observations = pd.concat([observations, ctdeep], ignore_index=True, sort=False)

    required = ["datetime_utc", "longitude", "latitude", "depth_m"]
    observations = observations.dropna(subset=required).reset_index(drop=True)
    observations["year"] = observations["datetime_utc"].dt.year
    observations["month"] = observations["datetime_utc"].dt.month

    ctdeep_inventory = pd.DataFrame([{
        "source": CTDEEP_SOURCE_NAME,
        "file": str(ctdeep_csv_path),
        "status": "included_west_boundary_only",
        "standardized_rows": int(observations["source"].eq(CTDEEP_SOURCE_NAME).sum()),
    }])
    inventory = pd.concat([inventory, ctdeep_inventory], ignore_index=True, sort=False)
    return observations, inventory


# ---------------------------------------------------------------------------
# 2. Boundary weights
# ---------------------------------------------------------------------------

def add_boundary_weights_with_ctdeep_west_only(
    observations: pd.DataFrame,
    grid_path: str | Path,
    gaussian_scale_km: float,
    max_distance_km: float,
) -> pd.DataFrame:
    """Add distance_<side>_km and weight_<side> columns for west, east and south.

    weight = exp(-0.5 * (distance / gaussian_scale_km)**2), and 0 beyond
    max_distance_km. So an observation on the boundary gets 1, one at 50 km
    (with a 50 km scale) gets 0.61, and one at 100 km gets 0.14.

    CT-DEEP I2 is an inshore Long Island Sound station, so it is only allowed
    to inform the west boundary: its east and south weights are set to 0.
    """
    weighted = add_boundary_proximity(
        observations,
        grid_path,
        weighting_method="gaussian",
        scale_km=gaussian_scale_km,
        max_distance_km=max_distance_km,
    )
    is_ctdeep = weighted["source"].eq(CTDEEP_SOURCE_NAME)
    weighted.loc[is_ctdeep, "weight_east"] = 0.0
    weighted.loc[is_ctdeep, "weight_south"] = 0.0
    return weighted


def calculate_time_weight_outside_model_years(
    years: pd.Series | np.ndarray,
    first_model_year: int,
    last_model_year: int,
    decay_scale_years: float | None,
) -> np.ndarray:
    """Return a 0-1 weight for each observation year.

    Years inside [first_model_year, last_model_year] get 1. Outside, the weight
    falls off as a Gaussian of the number of years outside the window:
        weight = exp(-0.5 * (years_outside / decay_scale_years)**2)
    e.g. with a 15-year scale, 15 years before the window -> 0.61, 30 -> 0.14.
    decay_scale_years=None turns time weighting off (all weights 1).
    """
    years = np.asarray(years, dtype=float)
    if decay_scale_years is None:
        return np.ones_like(years)

    years_before_window = np.clip(first_model_year - years, 0.0, None)
    years_after_window = np.clip(years - last_model_year, 0.0, None)
    years_outside = years_before_window + years_after_window
    return np.exp(-0.5 * (years_outside / decay_scale_years) ** 2)


def apply_time_weighting_to_boundary_weights(
    weighted: pd.DataFrame,
    first_model_year: int,
    last_model_year: int,
    decay_scale_years: float | None,
) -> pd.DataFrame:
    """Multiply each weight_<side> column by the time weight.

    The time weight is stored in a "time_weight" column so it can be plotted.
    With decay_scale_years=None, the weights are unchanged.
    """
    result = weighted.copy()
    result["time_weight"] = calculate_time_weight_outside_model_years(
        result["year"], first_model_year, last_model_year, decay_scale_years
    )
    for side in BOUNDARY_SIDES:
        result[f"weight_{side}"] = result[f"weight_{side}"] * result["time_weight"]
    return result


def share_of_boundary_weight_by_source(
    weighted: pd.DataFrame,
    variable: str,
    max_depth_m: float,
) -> pd.DataFrame:
    """Fraction of each boundary's total weight contributed by each source.

    Only rows with a value of `variable` and depth <= max_depth_m count.
    Returns a table: rows = source, columns = boundary side, values sum to 1
    down each column. A source with 0.95 provides 95% of that boundary's weight.
    """
    usable = weighted[weighted[variable].notna() & (weighted["depth_m"] <= max_depth_m)]
    shares = {}
    for side in BOUNDARY_SIDES:
        weight_by_source = usable.groupby("source")[f"weight_{side}"].sum()
        total_weight = weight_by_source.sum()
        shares[side] = weight_by_source / total_weight if total_weight > 0 else weight_by_source * np.nan
    return pd.DataFrame(shares).fillna(0.0)


# ---------------------------------------------------------------------------
# Helpers for the methods notebook
# ---------------------------------------------------------------------------

def add_potential_density_and_spiciness(observations: pd.DataFrame) -> pd.DataFrame:
    """Add sigma0 (potential density anomaly, kg m-3) and spiciness0 (TEOS-10).

    sigma0 tells you how dense a water parcel is (vertical position / mixing);
    spiciness0 tells warm-salty from cold-fresh water at the same density
    (water-mass type). Rows without temperature, salinity, depth and position
    get NaN.
    """
    result = observations.copy()
    result["sigma0"] = np.nan
    result["spiciness0"] = np.nan

    has_hydrography = (
        result["temperature_c"].notna()
        & result["practical_salinity"].notna()
        & (result["practical_salinity"] > 0)
        & result["depth_m"].notna()
        & result["longitude"].notna()
        & result["latitude"].notna()
    )
    rows = result[has_hydrography]
    pressure_dbar = gsw.p_from_z(-rows["depth_m"].to_numpy(float), rows["latitude"].to_numpy(float))
    absolute_salinity = gsw.SA_from_SP(
        rows["practical_salinity"].to_numpy(float),
        pressure_dbar,
        rows["longitude"].to_numpy(float),
        rows["latitude"].to_numpy(float),
    )
    conservative_temperature = gsw.CT_from_t(
        absolute_salinity, rows["temperature_c"].to_numpy(float), pressure_dbar
    )
    result.loc[has_hydrography, "sigma0"] = gsw.sigma0(absolute_salinity, conservative_temperature)
    result.loc[has_hydrography, "spiciness0"] = gsw.spiciness0(absolute_salinity, conservative_temperature)
    return result


def _numeric_rows_from_text_file(path: str | Path) -> list[list[float]]:
    """Return the rows of a whitespace-separated text file that start with a year.

    Title and header lines (which do not start with a number) are skipped.
    """
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            rows.append([float(part) for part in parts])
        except ValueError:
            continue  # a title or column-header line
    return rows


def load_hurrell_monthly_nao_index(path: str | Path) -> pd.DataFrame:
    """Load the Hurrell station-based monthly NAO text file.

    File layout: one row per year, then 12 monthly values (Jan..Dec);
    -999 means missing. Returns a long table with columns year, month, nao.
    """
    records = []
    for row in _numeric_rows_from_text_file(path):
        year = int(row[0])
        for month, value in enumerate(row[1:13], start=1):
            if value > NAO_MISSING_VALUE + 1:
                records.append({"year": year, "month": month, "nao": value})
    return pd.DataFrame(records)


def load_hurrell_winter_djfm_nao_index(path: str | Path) -> pd.DataFrame:
    """Load the Hurrell station-based winter (DJFM) NAO text file.

    The value for year N averages Dec of year N-1 with Jan-Mar of year N.
    Use this file directly: the provider notes it is NOT the same as averaging
    the monthly index (each index is normalized separately).
    Returns columns year, nao_djfm.
    """
    records = []
    for row in _numeric_rows_from_text_file(path):
        year, value = int(row[0]), row[1]
        if value > NAO_MISSING_VALUE + 1:
            records.append({"year": year, "nao_djfm": value})
    return pd.DataFrame(records)
