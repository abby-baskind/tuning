"""Whole-water-column metabolism from a ROMS-CoSiNE station file.

The calculation follows the one-dimensional oxygen balance used by Caffrey
et al. (2014), Oviatt et al. (2017), and Baskind et al. (2025)::

    dI_O2/dt = P_O2 - R_O2 + J_O2

``J_O2`` is positive from the atmosphere into the water, production is
positive oxygen production, and respiration is positive oxygen consumption.
Consequently, ``NEM = dI_O2/dt - J_O2`` and the inferred residual respiration
is ``P_O2 - NEM``.  Transport is not explicitly represented, so the residual
respiration can contain unresolved transport.

Phytoplankton production is adapted from ``Cosine_phyto_prod_resp.m`` by
Dave Ullman (dullman@uri.edu).  The oxygen stoichiometry follows Kremer and
Nixon (1978).  ROMS depth integration follows the Vtransform equations of
Shchepetkin and McWilliams (2005), with implementation provenance from a 2009
MATLAB function by Neil Banas supplied to A. Baskind by S. Siedlecki on
2026-06-23.

References
----------
* Shchepetkin and McWilliams (2005), doi:10.1016/j.ocemod.2004.08.002
* Garcia and Gordon (1992), doi:10.4319/lo.1992.37.6.1307
* Kremer et al. (2003), doi:10.1007/BF02803341
* Caffrey et al. (2014), doi:10.1007/s12237-013-9701-5
* Oviatt et al. (2017), doi:10.1016/j.ecss.2017.09.026
* Baskind et al. (2025), doi:10.3389/fmars.2025.1552350
* Kremer and Nixon (1978), A Coastal Marine Ecosystem: Simulation and
  Analysis, Ecological Studies 24
* McDougall and Barker (2011), TEOS-10/GSW Oceanographic Toolbox manual
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import gsw
import numpy as np
import pandas as pd
import xarray as xr


SECONDS_PER_DAY = 86_400.0
EXPECTED_INTERVAL_SECONDS = 1_800
EPSILON_NUTRIENT_PARTITION = 1.0e-6

MASS_BALANCE_CITATIONS = (
    "Caffrey et al. (2014), doi:10.1007/s12237-013-9701-5; "
    "Oviatt et al. (2017), doi:10.1016/j.ecss.2017.09.026; "
    "Baskind et al. (2025), doi:10.3389/fmars.2025.1552350"
)

STATE_VARIABLES = {
    "oxygen", "temp", "salt", "NO3", "NH4", "PO4", "SiOH4",
    "smallphytoplankton", "diatom", "swrad", "kdPAR", "zeta", "SOD",
}
VERTICAL_VARIABLES = {"h", "Vtransform", "hc", "s_rho", "s_w", "Cs_r", "Cs_w"}
PRODUCTION_PARAMETERS = {
    "akno3s1", "akno3s2", "aknh4s1", "aknh4s2", "akpo4s1", "akpo4s2",
    "aksio4s2", "gmaxs1", "gmaxs2", "amaxs1", "amaxs2", "PARfrac",
    "pis1", "pis2", "q10_phyto_prod", "o2no", "o2nh",
}
STATION_METADATA_VARIABLES = {"lat_rho", "lon_rho"}
REQUIRED_VARIABLES = (
    STATE_VARIABLES | VERTICAL_VARIABLES | PRODUCTION_PARAMETERS
    | STATION_METADATA_VARIABLES
)

AMOUNT_VARIABLES = (
    "oxygen_inventory_change",
    "gas_exchange",
    "phytoplankton_production",
    "small_phytoplankton_nitrate_production",
    "small_phytoplankton_ammonium_production",
    "diatom_nitrate_production",
    "diatom_ammonium_production",
    "net_ecosystem_metabolism",
    "residual_respiration",
    "sediment_oxygen_demand",
)


def _as_scalar(dataset: xr.Dataset, name: str) -> float:
    values = np.asarray(dataset[name].values)
    if values.size != 1:
        raise ValueError(f"{name!r} must be scalar after station selection; shape={values.shape}")
    value = float(values.reshape(-1)[0])
    if not np.isfinite(value):
        raise ValueError(f"{name!r} is not finite")
    return value


def _parse_station_names(path: str | Path) -> list[str]:
    """Read station comments in the order used by a ROMS station file."""

    names: list[str] = []
    inside_positions = False
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("POS"):
            inside_positions = True
            continue
        if not inside_positions or "!" not in line:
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


def _resolve_station(
    dataset: xr.Dataset,
    station: int | str,
    station_definition_file: str | Path | None,
) -> tuple[int, str | None]:
    count = dataset.sizes.get("station", 0)
    if count == 0:
        raise ValueError("Station file has no 'station' dimension")

    names: list[str] | None = None
    if station_definition_file is not None:
        names = _parse_station_names(station_definition_file)
        if len(names) != count:
            raise ValueError(
                f"Station definition has {len(names)} names but station file has {count} stations"
            )

    if isinstance(station, str):
        if names is None:
            raise ValueError("Selecting by station name requires station_definition_file")
        normalized = " ".join(station.split())
        matches = [index for index, name in enumerate(names) if name == normalized]
        if len(matches) != 1:
            raise KeyError(f"Expected one station named {normalized!r}; found {len(matches)}")
        index = matches[0]
    else:
        index = int(station)
        if not 0 <= index < count:
            raise IndexError(f"Station index {index} is outside [0, {count - 1}]")
    return index, names[index] if names is not None else None


def _validate_station_dataset(dataset: xr.Dataset) -> None:
    missing = REQUIRED_VARIABLES - set(dataset.variables)
    if missing:
        raise KeyError(f"Station file is missing required variables: {sorted(missing)}")
    if dataset.sizes.get("s_rho") != 15 or dataset.sizes.get("s_w") != 16:
        raise ValueError(
            "Expected 15 s_rho levels and 16 s_w interfaces; "
            f"found {dataset.sizes.get('s_rho')} and {dataset.sizes.get('s_w')}"
        )
    if "ocean_time" not in dataset:
        raise KeyError("Station file has no ocean_time coordinate")
    times = np.asarray(dataset["ocean_time"].values).astype("datetime64[ns]")
    if len(times) < 2 or np.any(np.isnat(times)):
        raise ValueError("ocean_time must contain at least two finite timestamps")
    differences = np.diff(times).astype("timedelta64[s]").astype(np.int64)
    if np.any(differences <= 0):
        raise ValueError("ocean_time must be strictly increasing without duplicates")
    invalid = differences != EXPECTED_INTERVAL_SECONDS
    if np.any(invalid):
        examples = np.unique(differences[invalid])[:5].tolist()
        raise ValueError(
            "Model output must be a complete 30-minute record; "
            f"unexpected interval seconds include {examples}"
        )


def roms_vertical_geometry(dataset: xr.Dataset) -> xr.Dataset:
    """Calculate dynamic ROMS rho depths, w depths, and layer thicknesses.

    The station dimension must already have been selected.  Stored ``s`` and
    ``Cs`` arrays are used directly, avoiding reconstruction of the stretching
    curves.  ``zeta`` is retained at every timestamp.
    """

    h = _as_scalar(dataset, "h")
    hc = _as_scalar(dataset, "hc")
    transform = int(round(_as_scalar(dataset, "Vtransform")))
    zeta = np.asarray(dataset["zeta"].values, dtype=float)
    if not np.all(np.isfinite(zeta)):
        raise ValueError("zeta contains missing or nonfinite values")

    def depths(s: np.ndarray, cs: np.ndarray) -> np.ndarray:
        if transform == 2:
            z0 = (hc * s + h * cs) / (hc + h)
            return zeta[:, None] + (zeta[:, None] + h) * z0[None, :]
        if transform == 1:
            z0 = hc * s + (h - hc) * cs
            return z0[None, :] + zeta[:, None] * (1.0 + z0[None, :] / h)
        raise ValueError(f"Unsupported ROMS Vtransform={transform}")

    z_rho = depths(
        np.asarray(dataset["s_rho"].values, dtype=float),
        np.asarray(dataset["Cs_r"].values, dtype=float),
    )
    z_w = depths(
        np.asarray(dataset["s_w"].values, dtype=float),
        np.asarray(dataset["Cs_w"].values, dtype=float),
    )
    layer_thickness = np.diff(z_w, axis=1)
    if np.any(~np.isfinite(layer_thickness)) or np.any(layer_thickness <= 0):
        raise ValueError("Calculated ROMS layer thicknesses must be finite and positive")
    expected_depth = h + zeta
    if not np.allclose(layer_thickness.sum(axis=1), expected_depth, rtol=1e-10, atol=1e-10):
        raise ValueError("ROMS layer thicknesses do not sum to h + zeta")

    return xr.Dataset(
        {
            "z_rho": (("ocean_time", "s_rho"), z_rho),
            "z_w": (("ocean_time", "s_w"), z_w),
            "layer_thickness": (("ocean_time", "s_rho"), layer_thickness),
            "water_depth": ("ocean_time", expected_depth),
        },
        coords={
            "ocean_time": dataset["ocean_time"].values,
            "s_rho": dataset["s_rho"].values,
            "s_w": dataset["s_w"].values,
        },
        attrs={
            "method": "ROMS terrain-following vertical transformation",
            "citation": "Shchepetkin and McWilliams (2005), doi:10.1016/j.ocemod.2004.08.002",
            "Vtransform": transform,
        },
    )


def _oxygen_inventory(dataset: xr.Dataset, geometry: xr.Dataset) -> xr.Dataset:
    oxygen = np.asarray(dataset["oxygen"].transpose("ocean_time", "s_rho").values, dtype=float)
    if np.any(~np.isfinite(oxygen)):
        raise ValueError("oxygen contains missing or nonfinite values")
    thickness = np.asarray(geometry["layer_thickness"].values, dtype=float)
    layer_inventory = oxygen * thickness
    inventory = layer_inventory.sum(axis=1)
    depth_average = inventory / np.asarray(geometry["water_depth"].values, dtype=float)
    return xr.Dataset(
        {
            "layer_oxygen_inventory": (("ocean_time", "s_rho"), layer_inventory),
            "column_oxygen_inventory": ("ocean_time", inventory),
            "depth_average_oxygen": ("ocean_time", depth_average),
        },
        coords={"ocean_time": dataset["ocean_time"].values, "s_rho": dataset["s_rho"].values},
    )


def oxygen_saturation_umol_kg(temperature_c: np.ndarray, salinity: np.ndarray) -> np.ndarray:
    """Garcia and Gordon (1992) combined-fit oxygen saturation in umol kg-1."""

    temperature_c = np.asarray(temperature_c, dtype=float)
    salinity = np.asarray(salinity, dtype=float)
    ts = np.log((298.15 - temperature_c) / (273.15 + temperature_c))
    a0, a1, a2, a3, a4, a5 = 5.80818, 3.20684, 4.11890, 4.93845, 1.01567, 1.41575
    b0, b1, b2, b3 = -7.01211e-3, -7.25958e-3, -7.93334e-3, -5.54491e-3
    c0 = -1.32412e-7
    log_o2 = (
        a0 + a1 * ts + a2 * ts**2 + a3 * ts**3 + a4 * ts**4 + a5 * ts**5
        + salinity * (b0 + b1 * ts + b2 * ts**2 + b3 * ts**3)
        + c0 * salinity**2
    )
    return np.exp(log_o2)


def _wind_speed_at_station(
    wind_dataset: xr.Dataset,
    longitude: float,
    latitude: float,
    target_times: np.ndarray,
) -> np.ndarray:
    """Bilinearly sample wind in space and hold each record forward in time."""

    required = {"wind_time", "wind_lon", "wind_lat", "Uwind", "Vwind"}
    missing = required - set(wind_dataset.variables)
    if missing:
        raise KeyError(f"Wind file is missing required variables: {sorted(missing)}")
    wind = wind_dataset.assign_coords(
        lon=np.asarray(wind_dataset["wind_lon"].values, dtype=float),
        lat=np.asarray(wind_dataset["wind_lat"].values, dtype=float),
    )
    lon_values = np.asarray(wind["lon"].values)
    lat_values = np.asarray(wind["lat"].values)
    if not lon_values.min() <= longitude <= lon_values.max():
        raise ValueError(f"Station longitude {longitude} is outside the wind grid")
    if not lat_values.min() <= latitude <= lat_values.max():
        raise ValueError(f"Station latitude {latitude} is outside the wind grid")

    point = wind[["Uwind", "Vwind"]].interp(lon=longitude, lat=latitude)
    wind_times = np.asarray(wind_dataset["wind_time"].values).astype("datetime64[ns]")
    if np.any(np.isnat(wind_times)) or np.any(np.diff(wind_times) <= np.timedelta64(0, "s")):
        raise ValueError("wind_time must be finite and strictly increasing")
    u = np.asarray(point["Uwind"].values, dtype=float)
    v = np.asarray(point["Vwind"].values, dtype=float)
    if np.any(~np.isfinite(u)) or np.any(~np.isfinite(v)):
        raise ValueError("Spatially interpolated wind contains missing values")

    targets = np.asarray(target_times).astype("datetime64[ns]")
    indices = np.searchsorted(wind_times, targets, side="right") - 1
    if np.any(indices < 0):
        raise ValueError("Wind record starts after the requested station interval")
    ages = (targets - wind_times[indices]).astype("timedelta64[s]").astype(np.int64)
    nominal = np.diff(wind_times).astype("timedelta64[s]").astype(np.int64)
    if len(nominal) and np.any(nominal > 6 * 60 * 60):
        raise ValueError("Wind record contains gaps longer than its expected six-hour spacing")
    if np.any(ages >= 6 * 60 * 60):
        raise ValueError("A target interval is not covered by a six-hour wind record")
    return np.hypot(u[indices], v[indices])


def _gas_exchange(
    dataset: xr.Dataset,
    geometry: xr.Dataset,
    wind_dataset: xr.Dataset,
    longitude: float,
    latitude: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return bubble-free oxygen gas flux, positive into the water."""

    s_rho = np.asarray(dataset["s_rho"].values, dtype=float)
    surface_index = int(np.argmax(s_rho))
    temperature = np.asarray(dataset["temp"].isel(s_rho=surface_index).values, dtype=float)
    salinity = np.asarray(dataset["salt"].isel(s_rho=surface_index).values, dtype=float)
    oxygen = np.asarray(dataset["oxygen"].isel(s_rho=surface_index).values, dtype=float)
    surface_z = np.asarray(geometry["z_rho"].isel(s_rho=surface_index).values, dtype=float)
    if np.any(~np.isfinite(temperature)) or np.any(~np.isfinite(salinity)) or np.any(~np.isfinite(oxygen)):
        raise ValueError("Surface temperature, salinity, and oxygen must be finite")
    if np.any(salinity < 0):
        raise ValueError("Surface salinity must be nonnegative")

    pressure = gsw.p_from_z(surface_z, latitude)
    absolute_salinity = gsw.SA_from_SP(salinity, pressure, longitude, latitude)
    conservative_temperature = gsw.CT_from_pt(absolute_salinity, temperature)
    density = gsw.rho(absolute_salinity, conservative_temperature, pressure)
    saturation = oxygen_saturation_umol_kg(temperature, salinity)
    observed_umol_kg = oxygen * 1000.0 / density
    saturation_deficit_atm = 0.209 * (saturation - observed_umol_kg) / saturation

    times = np.asarray(dataset["ocean_time"].values).astype("datetime64[ns]")
    wind_speed = _wind_speed_at_station(
        wind_dataset, longitude, latitude, times[:-1]
    )
    transfer_coefficient = 0.55 * np.exp(0.15 * wind_speed)
    # K [g O2 m-2 h-1 atm-1] * SD [atm] * 750 converts to mmol O2 m-2 d-1.
    flux_rate = transfer_coefficient * saturation_deficit_atm[:-1] * 750.0
    diagnostics = {
        "wind_speed": wind_speed,
        "transfer_coefficient": transfer_coefficient,
        "surface_density": density[:-1],
        "oxygen_saturation": saturation[:-1],
        "surface_oxygen_umol_kg": observed_umol_kg[:-1],
        "saturation_deficit": saturation_deficit_atm[:-1],
    }
    return flux_rate, diagnostics


def _clip_nonnegative(values: np.ndarray, name: str, counts: dict[str, int]) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(values)):
        raise ValueError(f"{name} contains missing or nonfinite values")
    counts[name] = int(np.count_nonzero(values < 0))
    return np.maximum(values, 0.0)


def _safe_monod(numerator: np.ndarray, half_saturation: float) -> np.ndarray:
    denominator = numerator + half_saturation
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator > 0,
    )


def _phytoplankton_production(
    dataset: xr.Dataset,
    geometry: xr.Dataset,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, int]]:
    """Reconstruct gross phytoplankton oxygen production at every timestamp."""

    order = ("ocean_time", "s_rho")
    clipped: dict[str, int] = {}
    no3 = _clip_nonnegative(dataset["NO3"].transpose(*order).values, "NO3", clipped)
    nh4 = _clip_nonnegative(dataset["NH4"].transpose(*order).values, "NH4", clipped)
    po4 = _clip_nonnegative(dataset["PO4"].transpose(*order).values, "PO4", clipped)
    sioh4 = _clip_nonnegative(dataset["SiOH4"].transpose(*order).values, "SiOH4", clipped)
    small_phyto = _clip_nonnegative(
        dataset["smallphytoplankton"].transpose(*order).values,
        "smallphytoplankton", clipped,
    )
    diatom = _clip_nonnegative(dataset["diatom"].transpose(*order).values, "diatom", clipped)
    temperature = np.asarray(dataset["temp"].transpose(*order).values, dtype=float)
    kdpar = np.asarray(dataset["kdPAR"].transpose(*order).values, dtype=float)
    swrad = np.asarray(dataset["swrad"].values, dtype=float)
    if np.any(~np.isfinite(temperature)) or np.any(~np.isfinite(kdpar)) or np.any(~np.isfinite(swrad)):
        raise ValueError("Production temperature, kdPAR, and swrad must be finite")
    if np.any(kdpar < 0):
        raise ValueError("kdPAR must be nonnegative")

    thickness = np.asarray(geometry["layer_thickness"].values, dtype=float)
    ntime, nz = thickness.shape
    par = np.zeros((ntime, nz), dtype=float)
    incoming = np.maximum(_as_scalar(dataset, "PARfrac") * swrad, 0.0)
    for level in range(nz - 1, -1, -1):
        attenuation = kdpar[:, level] * thickness[:, level]
        outgoing = incoming * np.exp(-attenuation)
        par[:, level] = np.divide(
            incoming - outgoing,
            attenuation,
            out=incoming.copy(),
            where=np.abs(attenuation) > 1.0e-14,
        )
        incoming = outgoing

    gmax1 = _as_scalar(dataset, "gmaxs1")
    gmax2 = _as_scalar(dataset, "gmaxs2")
    light1 = 1.0 - np.exp(-par * _as_scalar(dataset, "amaxs1") / gmax1)
    light2 = 1.0 - np.exp(-par * _as_scalar(dataset, "amaxs2") / gmax2)

    fno3_1 = np.exp(-_as_scalar(dataset, "pis1") * nh4) * _safe_monod(no3, _as_scalar(dataset, "akno3s1"))
    fno3_2 = np.exp(-_as_scalar(dataset, "pis2") * nh4) * _safe_monod(no3, _as_scalar(dataset, "akno3s2"))
    fnh4_1 = _safe_monod(nh4, _as_scalar(dataset, "aknh4s1"))
    fnh4_2 = _safe_monod(nh4, _as_scalar(dataset, "aknh4s2"))
    fpo4_1 = _safe_monod(po4, _as_scalar(dataset, "akpo4s1"))
    fpo4_2 = _safe_monod(po4, _as_scalar(dataset, "akpo4s2"))
    fsi_2 = _safe_monod(sioh4, _as_scalar(dataset, "aksio4s2"))

    limitation1 = np.minimum(fno3_1 + fnh4_1, fpo4_1) * light1
    limitation2 = np.minimum.reduce([fno3_2 + fnh4_2, fpo4_2, fsi_2]) * light2
    denominator1 = fno3_1 + fnh4_1 + EPSILON_NUTRIENT_PARTITION
    denominator2 = fno3_2 + fnh4_2 + EPSILON_NUTRIENT_PARTITION

    mu_no3_1 = gmax1 * limitation1 * fno3_1 / denominator1
    mu_nh4_1 = gmax1 * limitation1 * fnh4_1 / denominator1
    mu_no3_2 = gmax2 * limitation2 * fno3_2 / denominator2
    mu_nh4_2 = gmax2 * limitation2 * fnh4_2 / denominator2
    q10 = np.exp(np.log(_as_scalar(dataset, "q10_phyto_prod")) / 10.0 * (temperature - 15.0))

    no3_small = mu_no3_1 * small_phyto * q10
    nh4_small = mu_nh4_1 * small_phyto * q10
    no3_diatom = mu_no3_2 * diatom * q10
    nh4_diatom = mu_nh4_2 * diatom * q10
    no3_total = no3_small + no3_diatom
    nh4_total = nh4_small + nh4_diatom
    o2no = _as_scalar(dataset, "o2no")
    o2nh = _as_scalar(dataset, "o2nh")
    oxygen_layer_rate = o2no * no3_total + o2nh * nh4_total
    oxygen_column_rate = np.sum(oxygen_layer_rate * thickness, axis=1)

    diagnostics = {
        "par": par,
        "no3_small": no3_small,
        "nh4_small": nh4_small,
        "no3_diatom": no3_diatom,
        "nh4_diatom": nh4_diatom,
        "oxygen_layer_rate": oxygen_layer_rate,
        "small_phytoplankton_nitrate_rate": np.sum(o2no * no3_small * thickness, axis=1),
        "small_phytoplankton_ammonium_rate": np.sum(o2nh * nh4_small * thickness, axis=1),
        "diatom_nitrate_rate": np.sum(o2no * no3_diatom * thickness, axis=1),
        "diatom_ammonium_rate": np.sum(o2nh * nh4_diatom * thickness, axis=1),
    }
    return oxygen_column_rate, diagnostics, clipped


def _interval_dataset(
    dataset: xr.Dataset,
    geometry: xr.Dataset,
    inventory: xr.Dataset,
    wind_dataset: xr.Dataset,
    longitude: float,
    latitude: float,
) -> tuple[xr.Dataset, dict[str, int]]:
    times = np.asarray(dataset["ocean_time"].values).astype("datetime64[ns]")
    dt_seconds = np.diff(times).astype("timedelta64[s]").astype(np.int64)
    dt_days = dt_seconds / SECONDS_PER_DAY

    column_inventory = np.asarray(inventory["column_oxygen_inventory"].values, dtype=float)
    inventory_change = np.diff(column_inventory)
    gas_rate, gas_diagnostics = _gas_exchange(
        dataset, geometry, wind_dataset, longitude, latitude
    )
    production_rate_all, production_diagnostics, clipped = _phytoplankton_production(
        dataset, geometry
    )
    production_rate = production_rate_all[:-1]
    gas_amount = gas_rate * dt_days
    production_amount = production_rate * dt_days
    small_no3_amount = production_diagnostics["small_phytoplankton_nitrate_rate"][:-1] * dt_days
    small_nh4_amount = production_diagnostics["small_phytoplankton_ammonium_rate"][:-1] * dt_days
    diatom_no3_amount = production_diagnostics["diatom_nitrate_rate"][:-1] * dt_days
    diatom_nh4_amount = production_diagnostics["diatom_ammonium_rate"][:-1] * dt_days
    nem_amount = inventory_change - gas_amount
    respiration_amount = production_amount - nem_amount

    sod_rate = np.asarray(dataset["SOD"].values, dtype=float)[:-1]
    if np.any(~np.isfinite(sod_rate)):
        raise ValueError("SOD contains missing or nonfinite values")
    sod_amount = sod_rate * dt_days
    swrad = np.asarray(dataset["swrad"].values, dtype=float)[:-1]
    is_day = swrad > 0.0

    result = xr.Dataset(
        {
            "interval_end": ("interval_time", times[1:]),
            "interval_duration_days": ("interval_time", dt_days),
            "is_day": ("interval_time", is_day),
            "oxygen_inventory_change": ("interval_time", inventory_change),
            "gas_exchange": ("interval_time", gas_amount),
            "phytoplankton_production": ("interval_time", production_amount),
            "small_phytoplankton_nitrate_production": ("interval_time", small_no3_amount),
            "small_phytoplankton_ammonium_production": ("interval_time", small_nh4_amount),
            "diatom_nitrate_production": ("interval_time", diatom_no3_amount),
            "diatom_ammonium_production": ("interval_time", diatom_nh4_amount),
            "net_ecosystem_metabolism": ("interval_time", nem_amount),
            "residual_respiration": ("interval_time", respiration_amount),
            "sediment_oxygen_demand": ("interval_time", sod_amount),
            "oxygen_inventory_tendency": ("interval_time", inventory_change / dt_days),
            "gas_exchange_rate": ("interval_time", gas_rate),
            "phytoplankton_production_rate": ("interval_time", production_rate),
            "net_ecosystem_metabolism_rate": ("interval_time", nem_amount / dt_days),
            "residual_respiration_rate": ("interval_time", respiration_amount / dt_days),
            "sediment_oxygen_demand_rate": ("interval_time", sod_rate),
            "wind_speed": ("interval_time", gas_diagnostics["wind_speed"]),
            "oxygen_transfer_coefficient": ("interval_time", gas_diagnostics["transfer_coefficient"]),
            "surface_density": ("interval_time", gas_diagnostics["surface_density"]),
            "oxygen_saturation": ("interval_time", gas_diagnostics["oxygen_saturation"]),
            "surface_oxygen_umol_kg": ("interval_time", gas_diagnostics["surface_oxygen_umol_kg"]),
            "saturation_deficit": ("interval_time", gas_diagnostics["saturation_deficit"]),
        },
        coords={"interval_time": times[:-1]},
        attrs={
            "gas_exchange_sign": "positive from atmosphere into water",
            "respiration_sign": "positive oxygen consumption",
            "SOD_sign": "positive oxygen flux from water into sediment",
            "day_night_rule": "interval inherits swrad from its starting timestamp; day when swrad > 0",
            "mass_balance_citations": MASS_BALANCE_CITATIONS,
            "production_attribution": "Adapted from Cosine_phyto_prod_resp.m by Dave Ullman (dullman@uri.edu)",
        },
    )
    for name in AMOUNT_VARIABLES:
        result[name].attrs["units"] = "mmol O2 m-2"
    for name in [item for item in result.data_vars if item.endswith("_rate") or item.endswith("_tendency")]:
        result[name].attrs["units"] = "mmol O2 m-2 d-1"
    result["wind_speed"].attrs["units"] = "m s-1"
    result["surface_density"].attrs["units"] = "kg m-3"
    result["oxygen_saturation"].attrs["units"] = "umol O2 kg-1"
    result["surface_oxygen_umol_kg"].attrs["units"] = "umol O2 kg-1"
    result["saturation_deficit"].attrs["units"] = "atm"
    result["oxygen_transfer_coefficient"].attrs["units"] = "g O2 m-2 h-1 atm-1"
    return result, clipped


def _aggregate_indices(
    interval: xr.Dataset,
    groups: Iterable[tuple[object, np.ndarray]],
    dimension: str,
) -> xr.Dataset:
    labels: list[object] = []
    values: dict[str, list[float]] = {}
    durations: list[float] = []
    day_durations: list[float] = []
    night_durations: list[float] = []
    for label, indices in groups:
        indices = np.asarray(indices, dtype=int)
        if indices.size == 0:
            continue
        labels.append(label)
        dt = np.asarray(interval["interval_duration_days"].values)[indices]
        day = np.asarray(interval["is_day"].values, dtype=bool)[indices]
        durations.append(float(dt.sum()))
        day_durations.append(float(dt[day].sum()))
        night_durations.append(float(dt[~day].sum()))
        for name in AMOUNT_VARIABLES:
            amount = np.asarray(interval[name].values, dtype=float)[indices]
            values.setdefault(f"{name}_total", []).append(float(amount.sum()))
            values.setdefault(f"{name}_day_total", []).append(float(amount[day].sum()))
            values.setdefault(f"{name}_night_total", []).append(float(amount[~day].sum()))

    coordinates = np.asarray(labels)
    output = xr.Dataset(
        {
            "duration_days": (dimension, np.asarray(durations)),
            "daylight_duration_days": (dimension, np.asarray(day_durations)),
            "night_duration_days": (dimension, np.asarray(night_durations)),
            **{name: (dimension, np.asarray(data)) for name, data in values.items()},
        },
        coords={dimension: coordinates},
        attrs=dict(interval.attrs),
    )
    output["duration_days"].attrs["units"] = "day"
    output["daylight_duration_days"].attrs["units"] = "day"
    output["night_duration_days"].attrs["units"] = "day"
    for name in AMOUNT_VARIABLES:
        total = output[f"{name}_total"]
        output[f"{name}_mean_rate"] = total / output["duration_days"]
        total.attrs["units"] = "mmol O2 m-2"
        output[f"{name}_day_total"].attrs["units"] = "mmol O2 m-2"
        output[f"{name}_night_total"].attrs["units"] = "mmol O2 m-2"
        output[f"{name}_mean_rate"].attrs["units"] = "mmol O2 m-2 d-1"
    return output


def _calendar_aggregate(interval: xr.Dataset, frequency: str) -> xr.Dataset:
    times = pd.DatetimeIndex(interval["interval_time"].values)
    if frequency == "monthly":
        periods = times.to_period("M")
        dimension = "month"
        labels = [period.to_timestamp().to_datetime64() for period in periods.unique()]
    elif frequency == "annual":
        periods = times.to_period("Y")
        dimension = "year"
        labels = np.asarray([period.year for period in periods.unique()], dtype=int)
    else:
        raise ValueError("frequency must be 'monthly' or 'annual'")
    unique = periods.unique()
    groups = [(label, np.flatnonzero(periods == period)) for label, period in zip(labels, unique)]
    output = _aggregate_indices(interval, groups, dimension)
    output.attrs["aggregation"] = f"direct sum of complete 30-minute intervals by calendar {dimension}"
    return output


def _daily_aggregate(interval: xr.Dataset, swrad: np.ndarray) -> xr.Dataset:
    day_at_timestamp = np.asarray(swrad, dtype=float) > 0.0
    # Do not treat a record that begins in daylight as a known dawn: its
    # preceding night is outside the file and the first biological day is partial.
    previous_day_state = np.r_[day_at_timestamp[0], day_at_timestamp[:-1]]
    dawn_indices = np.flatnonzero(day_at_timestamp & ~previous_day_state)
    groups: list[tuple[np.datetime64, np.ndarray]] = []
    interval_count = interval.sizes["interval_time"]
    for start, stop in zip(dawn_indices[:-1], dawn_indices[1:]):
        if stop <= interval_count:
            groups.append((interval["interval_time"].values[start], np.arange(start, stop)))
    output = _aggregate_indices(interval, groups, "dawn_time")
    output.attrs["aggregation"] = "dawn-to-dawn; boundary days without a following dawn are omitted"
    return output


def calculate_station_metabolism(
    station_file: str | Path,
    wind_file: str | Path,
    *,
    station: int | str,
    station_definition_file: str | Path | None = None,
    include_interval: bool = False,
    include_daily: bool = False,
) -> dict[str, xr.Dataset]:
    """Calculate monthly and annual metabolism for one ROMS station.

    Parameters
    ----------
    station_file
        ROMS station NetCDF containing a complete 30-minute record.
    wind_file
        Six-hourly gridded Uwind/Vwind forcing.  Wind is assumed to be at
        10 m, interpolated bilinearly in space, and held constant until the
        next forcing record (no temporal linear interpolation).
    station
        Zero-based integer station index, or an exact station name when
        ``station_definition_file`` is supplied.
    station_definition_file
        Optional ROMS stations input file used to resolve or verify names.
    include_interval, include_daily
        Return detailed interval or dawn-to-dawn datasets.  Monthly and annual
        outputs are always returned.

    Returns
    -------
    dict of xarray.Dataset
        ``monthly`` and ``annual`` by default, with optional ``interval`` and
        ``daily`` entries.  Amounts are mmol O2 m-2 and mean rates are
        mmol O2 m-2 d-1.
    """

    station_file = Path(station_file)
    wind_file = Path(wind_file)
    if not station_file.is_file():
        raise FileNotFoundError(f"Station file does not exist: {station_file}")
    if not wind_file.is_file():
        raise FileNotFoundError(f"Wind file does not exist: {wind_file}")

    with xr.open_dataset(station_file) as source:
        index, station_name = _resolve_station(source, station, station_definition_file)
        # Loading only the metabolism inputs avoids pulling unrelated velocity,
        # carbonate, and sediment state variables from a large annual file.
        selected = source[sorted(REQUIRED_VARIABLES)].isel(station=index).load()
    _validate_station_dataset(selected)
    longitude = _as_scalar(selected, "lon_rho")
    latitude = _as_scalar(selected, "lat_rho")

    geometry = roms_vertical_geometry(selected)
    inventory = _oxygen_inventory(selected, geometry)
    with xr.open_dataset(wind_file) as wind:
        interval, clipped = _interval_dataset(
            selected, geometry, inventory, wind, longitude, latitude
        )

    common_attrs = {
        "station_file": str(station_file),
        "wind_file": str(wind_file),
        "station_index_zero_based": index,
        "station_name": station_name or "not supplied",
        "station_longitude": longitude,
        "station_latitude": latitude,
        "transport_assumption": "unresolved transport is assumed negligible; residual respiration can contain transport",
        "gas_exchange_method": "Kremer et al. (2003), no bubble flux",
        "wind_time_method": "six-hour wind held constant until next record",
        "oxygen_saturation_method": "Garcia and Gordon (1992), combined coefficients",
        "density_method": "TEOS-10 GSW using surface salinity, potential temperature, pressure, and location",
        "negative_value_clipping_counts": "; ".join(f"{key}={value}" for key, value in sorted(clipped.items())),
    }
    interval.attrs.update(common_attrs)
    monthly = _calendar_aggregate(interval, "monthly")
    annual = _calendar_aggregate(interval, "annual")
    results: dict[str, xr.Dataset] = {"monthly": monthly, "annual": annual}
    if include_daily:
        daily = _daily_aggregate(interval, np.asarray(selected["swrad"].values))
        daily.attrs.update(common_attrs)
        results["daily"] = daily
    if include_interval:
        results["interval"] = interval
    return results
