"""Standardize marine nutrient observations for boundary-condition analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import gsw
import h5py
import numpy as np
import pandas as pd


GOOD_QUALITY_FLAG = 2
MISSING_SENTINEL_MAX = -900.0

SOURCE_FILES = {
    "ECOA-1": Path("ECOA-1/2.2/data/0-data/Discrete_Underway_Data_12082016.xlsx"),
    "ECOA-2": Path("ECOA-2/2.2/data/0-data/ECOA2_Discrete_Underway_Data.xlsx"),
    "HB2204": Path("33HH20220531/1.1/data/0-data/33HH20220531_HB2204_Data.csv"),
    "GU1804": Path("EXPOCODE 33GG20180822/5.5/data/0-data/33GG20180822-GU1804_data.csv"),
    "HB1301": Path("EXPOCODE 33HH20130314/4.4/data/0-data/33HH20130314-HB1301-Leg1-4_data.csv"),
    "ECOA-3": Path("EXPOCODE 33RO20220806/1.1/data/0-data/ECOA_3_CTD_MasterDataSheet_09_26_2023.xlsx"),
    "PC2104": Path("PC2104/2.2/data/0-data/334B20210805-PC2104_Data.csv"),
    "NES-LTER": Path("nes-lter-nutrient-transect.csv"),
}

OCADS_SOURCES = ("HB2204", "GU1804", "HB1301", "PC2104")
VOLUME_ANALYTES = ("nox", "silicate", "ammonium", "phosphate", "oxygen")


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _measurement(frame: pd.DataFrame, column: str) -> pd.Series:
    values = _numeric(frame, column)
    return values.where(values > MISSING_SENTINEL_MAX)


def _first_measurement(frame: pd.DataFrame, columns: Iterable[str]) -> pd.Series:
    result = pd.Series(np.nan, index=frame.index, dtype=float)
    for column in columns:
        candidate = _measurement(frame, column)
        result = result.fillna(candidate)
    return result


def _utc_datetime(
    frame: pd.DataFrame,
    *,
    year: str,
    month: str,
    day: str,
    time: str,
) -> pd.Series:
    year_text = _numeric(frame, year).astype("Int64").astype("string")
    month_text = _numeric(frame, month).astype("Int64").astype("string").str.zfill(2)
    day_text = _numeric(frame, day).astype("Int64").astype("string").str.zfill(2)
    timestamp_text = (
        year_text
        + "-"
        + month_text
        + "-"
        + day_text
        + " "
        + frame[time].astype("string")
    )
    return pd.to_datetime(timestamp_text, format="mixed", errors="coerce", utc=True)


def _quality_measurement(
    frame: pd.DataFrame,
    value_column: str,
    flag_column: str,
) -> tuple[pd.Series, pd.Series]:
    values = _measurement(frame, value_column)
    flags = _numeric(frame, flag_column)
    return values.where(flags == GOOD_QUALITY_FLAG), flags


def _quality_measurement_with_flags(
    frame: pd.DataFrame,
    value_column: str,
    flag_column: str,
    accepted_flags: set[int],
) -> tuple[pd.Series, pd.Series]:
    values = _measurement(frame, value_column)
    flags = _numeric(frame, flag_column)
    return values.where(flags.isin(accepted_flags)), flags


def combine_nitrate_nitrite(
    nitrate: pd.Series,
    nitrate_flag: pd.Series,
    nitrite: pd.Series,
    nitrite_flag: pd.Series,
) -> pd.DataFrame:
    """Use quality nitrate and add nitrite only when quality nitrite exists."""

    nitrate_good = nitrate.notna() & (nitrate > MISSING_SENTINEL_MAX) & (
        nitrate_flag == GOOD_QUALITY_FLAG
    )
    nitrite_good = nitrite.notna() & (nitrite > MISSING_SENTINEL_MAX) & (
        nitrite_flag == GOOD_QUALITY_FLAG
    )
    nox = nitrate.where(nitrate_good)
    both_good = nitrate_good & nitrite_good
    nox.loc[both_good] = nitrate.loc[both_good] + nitrite.loc[both_good]
    analyte = pd.Series(pd.NA, index=nitrate.index, dtype="string")
    analyte.loc[nitrate_good & ~nitrite_good] = "NO3_only"
    analyte.loc[both_good] = "NO3+NO2_derived"
    return pd.DataFrame(
        {
            "nitrate_umol_kg": nitrate.where(nitrate_good),
            "nitrite_umol_kg": nitrite.where(nitrite_good),
            "nox_umol_kg": nox,
            "analyte_basis": analyte,
        }
    )


def umol_kg_to_mmol_m3(
    concentration_umol_kg: pd.Series | np.ndarray | float,
    density_kg_m3: pd.Series | np.ndarray | float,
):
    """Convert a mass-specific concentration using in-situ density."""

    return concentration_umol_kg * density_kg_m3 / 1000.0


def calculate_density_and_concentration(frame: pd.DataFrame) -> pd.DataFrame:
    """Add TEOS-10 pressure, in-situ density, and volume concentration."""

    result = frame.copy()
    pressure = pd.to_numeric(result["pressure_dbar"], errors="coerce")
    pressure_source = result.get(
        "pressure_source",
        pd.Series(pd.NA, index=result.index, dtype="string"),
    ).astype("string")

    can_derive_pressure = (
        pressure.isna()
        & result["depth_m"].notna()
        & (result["depth_m"] >= 0)
        & result["latitude"].notna()
    )
    if can_derive_pressure.any():
        pressure.loc[can_derive_pressure] = gsw.p_from_z(
            -result.loc[can_derive_pressure, "depth_m"].to_numpy(dtype=float),
            result.loc[can_derive_pressure, "latitude"].to_numpy(dtype=float),
        )
        pressure_source.loc[can_derive_pressure] = "derived_from_depth"

    hydrography_available = (
        result["longitude"].notna()
        & result["latitude"].notna()
        & result["temperature_c"].notna()
        & result["practical_salinity"].notna()
        & pressure.notna()
        & (result["temperature_c"] > -10)
        & (result["practical_salinity"] >= 0)
        & (pressure >= 0)
    )
    density = pd.Series(np.nan, index=result.index, dtype=float)
    if hydrography_available.any():
        selected = result.loc[hydrography_available]
        selected_pressure = pressure.loc[hydrography_available].to_numpy(dtype=float)
        absolute_salinity = gsw.SA_from_SP(
            selected["practical_salinity"].to_numpy(dtype=float),
            selected_pressure,
            selected["longitude"].to_numpy(dtype=float),
            selected["latitude"].to_numpy(dtype=float),
        )
        density.loc[hydrography_available] = gsw.rho_t_exact(
            absolute_salinity,
            selected["temperature_c"].to_numpy(dtype=float),
            selected_pressure,
        )

    result["pressure_dbar"] = pressure
    result["pressure_source"] = pressure_source
    result["density_kg_m3"] = density
    for analyte in VOLUME_ANALYTES:
        mass_column = f"{analyte}_umol_kg"
        volume_column = f"{analyte}_umol_l"
        output_column = f"{analyte}_mmol_m3"
        converted = pd.Series(np.nan, index=result.index, dtype=float)
        if mass_column in result:
            converted = umol_kg_to_mmol_m3(result[mass_column], density)
        if volume_column in result:
            converted = converted.fillna(result[volume_column])
        result[output_column] = converted
    result["density_method"] = pd.Series(
        np.where(hydrography_available, "TEOS-10_in_situ", pd.NA),
        index=result.index,
        dtype="string",
    )
    return result


def _finalize(frame: pd.DataFrame) -> pd.DataFrame:
    available_columns = [
        column
        for analyte in ("nox", "silicate", "ammonium", "phosphate")
        for column in (f"{analyte}_umol_kg", f"{analyte}_umol_l")
        if column in frame
    ]
    selected = frame[frame[available_columns].notna().any(axis=1)].copy()
    selected = calculate_density_and_concentration(selected)
    selected["density_conversion_available"] = selected["nox_mmol_m3"].notna()
    return selected.reset_index(drop=True)


def _load_ecoa1(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Underway Data", header=1).iloc[1:].copy()
    nox, nox_flag = _quality_measurement(raw, "NO3+NO2", "NO3+NO2_FLAG")
    nitrate, _ = _quality_measurement(raw, "NO3", "NO3_FLAG")
    nitrite, _ = _quality_measurement(raw, "NO2", "NO2_FLAG")
    silicate, silicate_flag = _quality_measurement(raw, "SILCAT", "SILCAT_FLAG")
    phosphate, phosphate_flag = _quality_measurement(raw, "PO4", "PO4_FLAG")
    oxygen, oxygen_flag = _quality_measurement(raw, "OXYGEN", "OXYGEN_FLAG_W")
    frame = pd.DataFrame(
        {
            "source": "ECOA-1",
            "cruise_id": "ECOA-1",
            "sample_id": raw["Sample #"].astype("string"),
            "station_id": pd.Series(pd.NA, index=raw.index, dtype="string"),
            "observation_type": raw["Type"].astype("string"),
            "datetime_utc": _utc_datetime(
                raw, year="Year.1", month="Month.1", day="Day.1", time="Time.1"
            ),
            "longitude": _numeric(raw, "Longitude"),
            "latitude": _numeric(raw, "Latitude"),
            "depth_m": 0.0,
            "pressure_dbar": 0.0,
            "pressure_source": "surface_assumption",
            "temperature_c": _measurement(raw, "TSG SST"),
            "practical_salinity": _measurement(raw, "TSG Sal"),
            "nitrate_umol_kg": nitrate,
            "nitrite_umol_kg": nitrite,
            "nox_umol_kg": nox,
            "nox_umol_l": np.nan,
            "analyte_basis": pd.Series("NO3+NO2_reported", index=raw.index).where(nox.notna()),
            "nutrient_flag": nox_flag,
            "nox_flag": nox_flag,
            "silicate_umol_kg": silicate,
            "silicate_umol_l": np.nan,
            "silicate_flag": silicate_flag,
            "ammonium_umol_kg": np.nan,
            "ammonium_umol_l": np.nan,
            "ammonium_flag": np.nan,
            "phosphate_umol_kg": phosphate,
            "phosphate_umol_l": np.nan,
            "phosphate_flag": phosphate_flag,
            "oxygen_umol_kg": oxygen,
            "oxygen_umol_l": np.nan,
            "oxygen_flag": oxygen_flag,
            "oxygen_basis": "discrete_flagged",
            "source_file": str(path),
        }
    )
    return _finalize(frame)


def _load_ocads_csv(path: Path, source: str) -> pd.DataFrame:
    raw = pd.read_csv(path, skipinitialspace=True)
    nox, nox_flag = _quality_measurement(
        raw, "Nitrite_and_Nitrate_umol/kg", "Nutrients_Flag"
    )
    silicate, _ = _quality_measurement(raw, "Silicate_umol/kg", "Nutrients_Flag")
    ammonium, _ = _quality_measurement(raw, "Ammonium_umol/kg", "Nutrients_Flag")
    phosphate, _ = _quality_measurement(raw, "Phosphate_umol/kg", "Nutrients_Flag")
    oxygen = _measurement(raw, "CTDOXY_umol/kg")
    temperature = _first_measurement(
        raw,
        ("CTDTEMP_ITS90", "TSGTEMP_deg_C", "FlowThrough-Intake_Temperature_deg_C"),
    )
    salinity = _first_measurement(
        raw, ("CTDSAL_PSS78", "TSGSAL_PSS78", "Salinity_PSS78")
    )
    frame = pd.DataFrame(
        {
            "source": source,
            "cruise_id": raw["Cruise_ID"].astype("string").str.strip(),
            "sample_id": raw["Sample _ID"].astype("string"),
            "station_id": raw["Station_ID"].astype("string"),
            "observation_type": raw["Observation_Type"].astype("string"),
            "datetime_utc": _utc_datetime(
                raw,
                year="Year_UTC",
                month="Month_UTC",
                day="Day_UTC",
                time="Time_UTC",
            ),
            "longitude": _numeric(raw, "Longitude_Dec_Deg"),
            "latitude": _numeric(raw, "Latitude_Dec_Deg"),
            "depth_m": _measurement(raw, "Depth_meters"),
            "pressure_dbar": _measurement(raw, "CTDPRES_dbar"),
            "pressure_source": "reported",
            "temperature_c": temperature,
            "practical_salinity": salinity,
            "nitrate_umol_kg": np.nan,
            "nitrite_umol_kg": np.nan,
            "nox_umol_kg": nox,
            "nox_umol_l": np.nan,
            "analyte_basis": pd.Series("NO3+NO2_reported", index=raw.index).where(nox.notna()),
            "nutrient_flag": nox_flag,
            "nox_flag": nox_flag,
            "silicate_umol_kg": silicate,
            "silicate_umol_l": np.nan,
            "silicate_flag": nox_flag,
            "ammonium_umol_kg": ammonium,
            "ammonium_umol_l": np.nan,
            "ammonium_flag": nox_flag,
            "phosphate_umol_kg": phosphate,
            "phosphate_umol_l": np.nan,
            "phosphate_flag": nox_flag,
            "oxygen_umol_kg": oxygen,
            "oxygen_umol_l": np.nan,
            "oxygen_flag": np.nan,
            "oxygen_basis": pd.Series("CTD_unflagged", index=raw.index).where(oxygen.notna()),
            "source_file": str(path),
        }
    )
    frame.loc[frame["pressure_dbar"].isna(), "pressure_source"] = pd.NA
    return _finalize(frame)


def _load_ecoa3(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="CTD DATA", header=0).iloc[1:].copy()
    nitrate = _measurement(raw, "Nitrate")
    nitrite = _measurement(raw, "Nitrite")
    nitrate_flag = _numeric(raw, "Nitrate_flag")
    nitrite_flag = _numeric(raw, "Nitrite_flag")
    nutrients = combine_nitrate_nitrite(
        nitrate, nitrate_flag, nitrite, nitrite_flag
    )
    silicate, silicate_flag = _quality_measurement(raw, "Silicate", "Silicate_flag")
    ammonium, ammonium_flag = _quality_measurement(raw, "Ammonium", "Ammonium_flag")
    phosphate, phosphate_flag = _quality_measurement(raw, "Phosphate", "Phosphate_flag")
    oxygen, oxygen_flag = _quality_measurement(raw, "Oxygen", "Oxygen_flag.1")
    frame = pd.DataFrame(
        {
            "source": "ECOA-3",
            "cruise_id": raw["Cruise_ID"].astype("string"),
            "sample_id": raw["Sample_ID"].astype("string"),
            "station_id": raw["Station_ID"].astype("string"),
            "observation_type": "Niskin",
            "datetime_utc": _utc_datetime(
                raw,
                year="Year_UTC",
                month="Month_UTC",
                day="Day_UTC",
                time="Time_UTC",
            ),
            "longitude": _numeric(raw, "Longitude"),
            "latitude": _numeric(raw, "Latitude"),
            "depth_m": _measurement(raw, "Depth"),
            "pressure_dbar": np.nan,
            "pressure_source": pd.NA,
            "temperature_c": _measurement(raw, "CTDTEMP_ITS90"),
            "practical_salinity": _measurement(raw, "CTDSAL_PSS78"),
            "nitrate_umol_kg": nutrients["nitrate_umol_kg"],
            "nitrite_umol_kg": nutrients["nitrite_umol_kg"],
            "nox_umol_kg": nutrients["nox_umol_kg"],
            "nox_umol_l": np.nan,
            "analyte_basis": nutrients["analyte_basis"],
            "nutrient_flag": nitrate_flag,
            "nox_flag": nitrate_flag,
            "silicate_umol_kg": silicate,
            "silicate_umol_l": np.nan,
            "silicate_flag": silicate_flag,
            "ammonium_umol_kg": ammonium,
            "ammonium_umol_l": np.nan,
            "ammonium_flag": ammonium_flag,
            "phosphate_umol_kg": phosphate,
            "phosphate_umol_l": np.nan,
            "phosphate_flag": phosphate_flag,
            "oxygen_umol_kg": oxygen,
            "oxygen_umol_l": np.nan,
            "oxygen_flag": oxygen_flag,
            "oxygen_basis": pd.Series("discrete_flagged", index=raw.index).where(oxygen.notna()),
            "source_file": str(path),
        }
    )
    return _finalize(frame)


def _load_nes_lter(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, low_memory=False)
    nox, nox_flag = _quality_measurement_with_flags(
        raw, "nitrate_nitrite", "flag_nitrate_nitrite", {1}
    )
    silicate, silicate_flag = _quality_measurement_with_flags(
        raw, "silicate", "flag_silicate", {1}
    )
    ammonium, ammonium_flag = _quality_measurement_with_flags(
        raw, "ammonium", "flag_ammonium", {1}
    )
    phosphate, phosphate_flag = _quality_measurement_with_flags(
        raw, "phosphate", "flag_phosphate", {1}
    )
    frame = pd.DataFrame(
        {
            "source": "NES-LTER",
            "cruise_id": raw["cruise"].astype("string"),
            "sample_id": raw["sample_id"].astype("string"),
            "station_id": raw["nearest_station"].astype("string"),
            "observation_type": "Niskin",
            "datetime_utc": pd.to_datetime(raw["date_time_utc"], errors="coerce", utc=True),
            "longitude": _numeric(raw, "longitude"),
            "latitude": _numeric(raw, "latitude"),
            "depth_m": _measurement(raw, "depth"),
            "pressure_dbar": np.nan,
            "pressure_source": pd.NA,
            "temperature_c": np.nan,
            "practical_salinity": np.nan,
            "nitrate_umol_kg": np.nan,
            "nitrite_umol_kg": np.nan,
            "nox_umol_kg": np.nan,
            "nox_umol_l": nox,
            "analyte_basis": pd.Series("NO3+NO2_reported", index=raw.index).where(nox.notna()),
            "nutrient_flag": nox_flag,
            "nox_flag": nox_flag,
            "silicate_umol_kg": np.nan,
            "silicate_umol_l": silicate,
            "silicate_flag": silicate_flag,
            "ammonium_umol_kg": np.nan,
            "ammonium_umol_l": ammonium,
            "ammonium_flag": ammonium_flag,
            "phosphate_umol_kg": np.nan,
            "phosphate_umol_l": phosphate,
            "phosphate_flag": phosphate_flag,
            "oxygen_umol_kg": np.nan,
            "oxygen_umol_l": np.nan,
            "oxygen_flag": np.nan,
            "oxygen_basis": pd.NA,
            "replicate": raw["replicate"].astype("string"),
            "source_file": str(path),
        }
    )
    return _finalize(frame)


def _load_rebuck(path: Path) -> pd.DataFrame:
    """Load Gulf of Maine nutrient observations (Townsend et al. 2013; the "Rebuck" file); source concentrations are in µM.

    These rows get source = "GoM".
    """
    with h5py.File(path, "r") as source:
        def values(name: str) -> np.ndarray:
            return np.asarray(source[name]).reshape(-1).astype(float)

        raw = pd.DataFrame(
            {
                "nox": values("NO3_NO2"),
                "flag": values("flag_NO3_NO2"),
                "phosphate": values("PO4"),
                "phosphate_flag": values("flag_PO4"),
                "silicate": values("SiO4"),
                "silicate_flag": values("flag_SiO4"),
                "latitude": values("lat"),
                "longitude": values("lon"),
                "depth_m": values("sdepth"),
                "year": values("year"),
                "month": values("month"),
                "day": values("day"),
                "temperature_c": values("T"),
                "practical_salinity": values("S"),
            }
        )
    nox = _measurement(raw, "nox").where(
        (raw["flag"] == 0) & (raw["nox"] >= 0)
    )
    phosphate = _measurement(raw, "phosphate").where(
        (raw["phosphate_flag"] == 0) & (raw["phosphate"] >= 0)
    )
    silicate = _measurement(raw, "silicate").where(
        (raw["silicate_flag"] == 0) & (raw["silicate"] >= 0)
    )
    date_parts = raw[["year", "month", "day"]].copy()
    for column in date_parts:
        date_parts[column] = date_parts[column].where(
            date_parts[column].mod(1).eq(0)
        ).astype("Int64").astype("string")
    date_text = (
        date_parts["year"]
        + "-"
        + date_parts["month"].str.zfill(2)
        + "-"
        + date_parts["day"].str.zfill(2)
    )
    dates = pd.to_datetime(date_text, format="%Y-%m-%d", errors="coerce", utc=True)
    frame = pd.DataFrame(
        {
            "source": "GoM",
            "cruise_id": pd.NA,
            "sample_id": pd.Series(raw.index.astype(str), dtype="string"),
            "station_id": pd.NA,
            "observation_type": "discrete",
            "datetime_utc": dates,
            "longitude": raw["longitude"],
            "latitude": raw["latitude"],
            "depth_m": _measurement(raw, "depth_m"),
            "pressure_dbar": np.nan,
            "pressure_source": pd.NA,
            "temperature_c": _measurement(raw, "temperature_c"),
            "practical_salinity": _measurement(raw, "practical_salinity"),
            "nitrate_umol_kg": np.nan,
            "nitrite_umol_kg": np.nan,
            "nox_umol_kg": np.nan,
            "nox_umol_l": nox,
            "analyte_basis": pd.Series("NO3+NO2_reported", index=raw.index).where(nox.notna()),
            "nutrient_flag": raw["flag"],
            "nox_flag": raw["flag"],
            "silicate_umol_kg": np.nan,
            "silicate_umol_l": silicate,
            "silicate_flag": raw["silicate_flag"],
            "ammonium_umol_kg": np.nan,
            "ammonium_umol_l": np.nan,
            "ammonium_flag": np.nan,
            "phosphate_umol_kg": np.nan,
            "phosphate_umol_l": phosphate,
            "phosphate_flag": raw["phosphate_flag"],
            "oxygen_umol_kg": np.nan,
            "oxygen_umol_l": np.nan,
            "oxygen_flag": np.nan,
            "oxygen_basis": pd.NA,
            "source_file": str(path),
        }
    )
    return _finalize(frame)


def load_marine_boundary_observations(
    observation_root: str | Path,
    *,
    rebuck_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load quality-controlled nutrient observations and a source inventory."""

    root = Path(observation_root)
    resolved = {source: root / relative for source, relative in SOURCE_FILES.items()}
    missing = [str(path) for path in resolved.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing marine observation files:\n" + "\n".join(missing))

    frames = [_load_ecoa1(resolved["ECOA-1"])]
    frames.extend(_load_ocads_csv(resolved[source], source) for source in OCADS_SOURCES)
    frames.append(_load_ecoa3(resolved["ECOA-3"]))
    frames.append(_load_nes_lter(resolved["NES-LTER"]))
    if rebuck_path is not None:
        rebuck_file = Path(rebuck_path)
        if not rebuck_file.is_file():
            raise FileNotFoundError(f"Rebuck observation file not found: {rebuck_file}")
        frames.append(_load_rebuck(rebuck_file))
    observations = pd.concat(frames, ignore_index=True, sort=False)

    inventory_rows = []
    for source in SOURCE_FILES:
        if source == "ECOA-2":
            inventory_rows.append(
                {
                    "source": source,
                    "file": str(resolved[source]),
                    "status": "excluded_no_nutrient_columns",
                    "quality_samples": 0,
                }
            )
            continue
        source_rows = observations["source"] == source
        nox_quality = observations["nox_umol_kg"].notna() | observations["nox_umol_l"].notna()
        count = int((source_rows & nox_quality).sum())
        inventory_rows.append(
            {
                "source": source,
                "file": str(resolved[source]),
                "status": "included",
                "quality_samples": count,
                    "standardized_rows": int(source_rows.sum()),
            }
        )
    if rebuck_path is not None:
        rebuck_rows = observations["source"] == "GoM"
        inventory_rows.append(
            {
                "source": "GoM",
                "file": str(rebuck_path),
                "status": "included_flag_0",
                "quality_samples": int(observations.loc[rebuck_rows, "nox_umol_l"].notna().sum()),
                "quality_nox_samples": int(observations.loc[rebuck_rows, "nox_umol_l"].notna().sum()),
                "quality_phosphate_samples": int(observations.loc[rebuck_rows, "phosphate_umol_l"].notna().sum()),
                "quality_silicate_samples": int(observations.loc[rebuck_rows, "silicate_umol_l"].notna().sum()),
                "standardized_rows": int(rebuck_rows.sum()),
            }
        )
    inventory = pd.DataFrame(inventory_rows)
    return observations, inventory


def summarize_observations(observations: pd.DataFrame) -> pd.DataFrame:
    """Summarize temporal, vertical, concentration, and conversion coverage."""

    summary = (
        observations.groupby("source", sort=False)
        .agg(
            samples=("source", "size"),
            first_utc=("datetime_utc", "min"),
            last_utc=("datetime_utc", "max"),
            min_depth_m=("depth_m", "min"),
            max_depth_m=("depth_m", "max"),
            min_nox_mmol_m3=("nox_mmol_m3", "min"),
            max_nox_mmol_m3=("nox_mmol_m3", "max"),
            converted_samples=("density_conversion_available", "sum"),
        )
        .reset_index()
    )
    analytes = (
        observations.groupby("source", sort=False)["analyte_basis"]
        .agg(lambda values: ", ".join(sorted(set(values.dropna()))))
        .reset_index(name="analyte_basis")
    )
    summary = summary.merge(analytes, on="source", how="left")
    summary["conversion_percent"] = (
        100.0 * summary["converted_samples"] / summary["samples"]
    )
    return summary
