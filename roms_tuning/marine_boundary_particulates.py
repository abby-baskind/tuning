"""Standardize particulate organic carbon and nitrogen boundary observations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ATOMIC_MASS_C_MG_PER_MMOL = 12.0107
ATOMIC_MASS_N_MG_PER_MMOL = 14.0067
MODEL_CN_MOLAR_RATIO = 8.46

SOURCE_FILES = {
    "ECOA-1": Path("ECOA-1/2.2/data/0-data/Discrete_Underway_Data_12082016.xlsx"),
    "NES-LTER": Path("nes-lter-poc-transect.csv"),
}


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _utc_from_ecoa1(frame: pd.DataFrame) -> pd.Series:
    year = _numeric(frame, "Year.1").astype("Int64").astype("string")
    month = _numeric(frame, "Month.1").astype("Int64").astype("string").str.zfill(2)
    day = _numeric(frame, "Day.1").astype("Int64").astype("string").str.zfill(2)
    text = year + "-" + month + "-" + day + " " + frame["Time.1"].astype("string")
    return pd.to_datetime(text, format="mixed", errors="coerce", utc=True)


def _add_cn_ratio(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["observed_cn_molar"] = result["poc_mmol_m3"] / result["pon_mmol_m3"]
    result.loc[result["pon_mmol_m3"] <= 0, "observed_cn_molar"] = np.nan
    return result


def _load_ecoa1(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Underway Data", header=1).iloc[1:].copy()
    poc_mass = _numeric(raw, "POC").where(_numeric(raw, "POC") > -900)
    pon_mass = _numeric(raw, "PN").where(_numeric(raw, "PN") > -900)
    poc_flag = _numeric(raw, "POC_FLAG")
    pon_flag = _numeric(raw, "PN_FLAG")
    # WOCE flag 6 denotes a reported mean of replicate measurements.
    poc_mass = poc_mass.where(poc_flag.isin({2, 6}))
    pon_mass = pon_mass.where(pon_flag.isin({2, 6}))
    frame = pd.DataFrame(
        {
            "source": "ECOA-1",
            "cruise_id": "ECOA-1",
            "station_id": pd.Series(pd.NA, index=raw.index, dtype="string"),
            "sample_id": raw["Sample #"].astype("string"),
            "datetime_utc": _utc_from_ecoa1(raw),
            "longitude": _numeric(raw, "Longitude"),
            "latitude": _numeric(raw, "Latitude"),
            "depth_m": 0.0,
            "replicate": pd.Series(pd.NA, index=raw.index, dtype="string"),
            "poc_mg_m3": poc_mass,
            "pon_mg_m3": pon_mass,
            "poc_mmol_m3": poc_mass / ATOMIC_MASS_C_MG_PER_MMOL,
            "pon_mmol_m3": pon_mass / ATOMIC_MASS_N_MG_PER_MMOL,
            "poc_flag": poc_flag,
            "pon_flag": pon_flag,
            "source_file": str(path),
        }
    )
    frame = frame[frame[["poc_mmol_m3", "pon_mmol_m3"]].notna().any(axis=1)].copy()
    return _add_cn_ratio(frame).reset_index(drop=True)


def _load_nes_lter(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, low_memory=False)
    poc_flag = _numeric(raw, "C_quality_flag")
    pon_flag = _numeric(raw, "N_quality_flag")
    poc = _numeric(raw, "POC_micromolar").where(poc_flag == 1)
    pon = _numeric(raw, "PON_micromolar").where(pon_flag == 1)
    frame = pd.DataFrame(
        {
            "source": "NES-LTER",
            "cruise_id": raw["cruise"].astype("string"),
            "station_id": raw["cast"].astype("string"),
            "sample_id": (
                raw["cruise"].astype("string")
                + "-"
                + raw["cast"].astype("string")
                + "-"
                + raw["niskin"].astype("string")
                + "-"
                + raw["replicate"].astype("string")
            ),
            "datetime_utc": pd.to_datetime(raw["date_time_utc"], errors="coerce", utc=True),
            "longitude": _numeric(raw, "longitude"),
            "latitude": _numeric(raw, "latitude"),
            "depth_m": _numeric(raw, "depth"),
            "replicate": raw["replicate"].astype("string"),
            "poc_mg_m3": _numeric(raw, "POC_microg_perL").where(poc_flag == 1),
            "pon_mg_m3": _numeric(raw, "PON_microg_perL").where(pon_flag == 1),
            # micromole per liter is numerically mmol per cubic meter.
            "poc_mmol_m3": poc,
            "pon_mmol_m3": pon,
            "poc_flag": poc_flag,
            "pon_flag": pon_flag,
            "source_file": str(path),
        }
    )
    frame = frame[frame[["poc_mmol_m3", "pon_mmol_m3"]].notna().any(axis=1)].copy()
    return _add_cn_ratio(frame).reset_index(drop=True)


def load_particulate_observations(
    observation_root: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load quality-controlled POC and PON observations in common units."""

    root = Path(observation_root)
    resolved = {name: root / relative for name, relative in SOURCE_FILES.items()}
    missing = [str(path) for path in resolved.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing particulate files:\n" + "\n".join(missing))
    frames = [_load_ecoa1(resolved["ECOA-1"]), _load_nes_lter(resolved["NES-LTER"])]
    observations = pd.concat(frames, ignore_index=True, sort=False)
    inventory = pd.DataFrame(
        [
            {
                "source": source,
                "file": str(resolved[source]),
                "rows": int((observations.source == source).sum()),
                "quality_poc": int(
                    ((observations.source == source) & observations.poc_mmol_m3.notna()).sum()
                ),
                "quality_pon": int(
                    ((observations.source == source) & observations.pon_mmol_m3.notna()).sum()
                ),
                "paired_poc_pon": int(
                    (
                        (observations.source == source)
                        & observations.poc_mmol_m3.notna()
                        & observations.pon_mmol_m3.notna()
                    ).sum()
                ),
            }
            for source in SOURCE_FILES
        ]
    )
    return observations, inventory
