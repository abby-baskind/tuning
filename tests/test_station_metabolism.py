import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from roms_tuning.station_metabolism import (
    _calendar_aggregate,
    _gas_exchange,
    _oxygen_inventory,
    _phytoplankton_production,
    _wind_speed_at_station,
    calculate_station_metabolism,
    roms_vertical_geometry,
)


def simple_vertical_dataset(times, station_dimension=False):
    ntime = len(times)
    s_rho = np.linspace(-1 + 1 / 30, -1 / 30, 15)
    s_w = np.linspace(-1, 0, 16)
    dimensions = ("ocean_time", "station", "s_rho") if station_dimension else ("ocean_time", "s_rho")
    profile_shape = (ntime, 1, 15) if station_dimension else (ntime, 15)
    time_station_dims = ("ocean_time", "station") if station_dimension else ("ocean_time",)
    time_station_shape = (ntime, 1) if station_dimension else (ntime,)

    data = {
        "oxygen": (dimensions, np.full(profile_shape, 250.0)),
        "temp": (dimensions, np.full(profile_shape, 15.0)),
        "salt": (dimensions, np.full(profile_shape, 30.0)),
        "NO3": (dimensions, np.full(profile_shape, 2.0)),
        "NH4": (dimensions, np.full(profile_shape, 1.0)),
        "PO4": (dimensions, np.full(profile_shape, 1.0)),
        "SiOH4": (dimensions, np.full(profile_shape, 5.0)),
        "smallphytoplankton": (dimensions, np.full(profile_shape, 1.0)),
        "diatom": (dimensions, np.full(profile_shape, 1.0)),
        "kdPAR": (dimensions, np.full(profile_shape, 0.2)),
        "swrad": (time_station_dims, np.zeros(time_station_shape)),
        "zeta": (time_station_dims, np.linspace(0.0, 0.2, ntime).reshape(time_station_shape)),
        "SOD": (time_station_dims, np.full(time_station_shape, 5.0)),
        "s_rho": ("s_rho", s_rho),
        "s_w": ("s_w", s_w),
        "Cs_r": ("s_rho", s_rho),
        "Cs_w": ("s_w", s_w),
        "Vtransform": 2,
        "hc": 3.0,
        "akno3s1": 0.5,
        "akno3s2": 0.5,
        "aknh4s1": 0.5,
        "aknh4s2": 0.5,
        "akpo4s1": 0.1,
        "akpo4s2": 0.1,
        "aksio4s2": 0.5,
        "gmaxs1": 1.0,
        "gmaxs2": 1.0,
        "amaxs1": 0.02,
        "amaxs2": 0.02,
        "PARfrac": 0.43,
        "pis1": 0.1,
        "pis2": 0.1,
        "q10_phyto_prod": 2.0,
        "o2no": 11.21,
        "o2nh": 9.21,
    }
    if station_dimension:
        data.update(
            {
                "h": ("station", [10.0]),
                "lon_rho": ("station", [-71.39]),
                "lat_rho": ("station", [41.57]),
            }
        )
        coordinates = {"ocean_time": times, "station": [0]}
    else:
        data.update({"h": 10.0, "lon_rho": -71.39, "lat_rho": 41.57})
        coordinates = {"ocean_time": times}
    return xr.Dataset(data, coords=coordinates)


def simple_wind_dataset(times):
    shape = (len(times), 2, 2)
    return xr.Dataset(
        {
            "wind_time": ("time", times),
            "wind_lon": ("lon", [-72.0, -71.0]),
            "wind_lat": ("lat", [41.0, 42.0]),
            "Uwind": (("time", "lat", "lon"), np.ones(shape) * np.arange(1, len(times) + 1)[:, None, None]),
            "Vwind": (("time", "lat", "lon"), np.zeros(shape)),
        }
    )


class VerticalGeometryTests(unittest.TestCase):
    def test_layers_are_positive_and_sum_to_dynamic_water_depth(self):
        times = pd.date_range("2005-01-01", periods=3, freq="30min")
        dataset = simple_vertical_dataset(times)
        geometry = roms_vertical_geometry(dataset)
        self.assertTrue(bool((geometry.layer_thickness > 0).all()))
        np.testing.assert_allclose(
            geometry.layer_thickness.sum("s_rho"), dataset.h + dataset.zeta
        )

    def test_uniform_oxygen_inventory_is_concentration_times_depth(self):
        times = pd.date_range("2005-01-01", periods=3, freq="30min")
        dataset = simple_vertical_dataset(times)
        geometry = roms_vertical_geometry(dataset)
        inventory = _oxygen_inventory(dataset, geometry)
        np.testing.assert_allclose(
            inventory.column_oxygen_inventory,
            250.0 * (dataset.h + dataset.zeta),
        )


class WindAndGasTests(unittest.TestCase):
    def test_six_hour_wind_is_held_until_next_record(self):
        wind_times = pd.date_range("2005-01-01", periods=3, freq="6h")
        target_times = pd.date_range("2005-01-01", periods=25, freq="30min")
        wind = simple_wind_dataset(wind_times)
        speed = _wind_speed_at_station(wind, -71.39, 41.57, target_times)
        np.testing.assert_allclose(speed[:12], 1.0)
        np.testing.assert_allclose(speed[12:24], 2.0)
        self.assertEqual(speed[24], 3.0)

    def test_under_and_supersaturation_have_opposite_flux_signs(self):
        times = pd.date_range("2005-01-01", periods=3, freq="30min")
        dataset = simple_vertical_dataset(times)
        geometry = roms_vertical_geometry(dataset)
        wind = simple_wind_dataset(pd.date_range("2005-01-01", periods=2, freq="6h"))
        low = dataset.copy(deep=True)
        low["oxygen"][:] = 100.0
        high = dataset.copy(deep=True)
        high["oxygen"][:] = 500.0
        low_flux, _ = _gas_exchange(low, geometry, wind, -71.39, 41.57)
        high_flux, _ = _gas_exchange(high, geometry, wind, -71.39, 41.57)
        self.assertTrue(np.all(low_flux > 0))
        self.assertTrue(np.all(high_flux < 0))


class ProductionTests(unittest.TestCase):
    def test_night_production_is_zero_and_day_partitions_are_positive(self):
        times = pd.date_range("2005-01-01", periods=2, freq="30min")
        dataset = simple_vertical_dataset(times)
        dataset["swrad"][:] = [0.0, 200.0]
        geometry = roms_vertical_geometry(dataset)
        rate, diagnostics, _ = _phytoplankton_production(dataset, geometry)
        self.assertEqual(rate[0], 0.0)
        self.assertGreater(rate[1], 0.0)
        for name in ("no3_small", "nh4_small", "no3_diatom", "nh4_diatom"):
            self.assertGreater(float(diagnostics[name][1].sum()), 0.0)
        np.testing.assert_allclose(
            rate,
            diagnostics["small_phytoplankton_nitrate_rate"]
            + diagnostics["small_phytoplankton_ammonium_rate"]
            + diagnostics["diatom_nitrate_rate"]
            + diagnostics["diatom_ammonium_rate"],
        )


class AggregationTests(unittest.TestCase):
    def test_months_sum_to_annual_and_mass_balance_closes(self):
        times = pd.date_range("2005-01-31 23:00", periods=6, freq="30min")
        n = len(times)
        production = np.arange(1, n + 1, dtype=float)
        nem = production * 0.25
        interval = xr.Dataset(
            {
                "interval_duration_days": ("interval_time", np.full(n, 1 / 48)),
                "is_day": ("interval_time", np.array([False, False, True, True, True, False])),
                "oxygen_inventory_change": ("interval_time", np.zeros(n)),
                "gas_exchange": ("interval_time", -nem),
                "phytoplankton_production": ("interval_time", production),
                "small_phytoplankton_nitrate_production": ("interval_time", production * 0.2),
                "small_phytoplankton_ammonium_production": ("interval_time", production * 0.3),
                "diatom_nitrate_production": ("interval_time", production * 0.1),
                "diatom_ammonium_production": ("interval_time", production * 0.4),
                "net_ecosystem_metabolism": ("interval_time", nem),
                "residual_respiration": ("interval_time", production - nem),
                "sediment_oxygen_demand": ("interval_time", np.ones(n)),
            },
            coords={"interval_time": times},
        )
        monthly = _calendar_aggregate(interval, "monthly")
        annual = _calendar_aggregate(interval, "annual")
        self.assertAlmostEqual(
            float(monthly.phytoplankton_production_total.sum()),
            float(annual.phytoplankton_production_total.sum()),
        )
        np.testing.assert_allclose(
            monthly.residual_respiration_total,
            monthly.phytoplankton_production_total
            - monthly.net_ecosystem_metabolism_total,
        )

    def test_default_api_returns_only_monthly_and_annual(self):
        times = pd.date_range("2005-01-01", periods=49, freq="30min")
        station = simple_vertical_dataset(times, station_dimension=True)
        hours = np.asarray(times.hour)
        station["swrad"][:, 0] = np.where((hours >= 7) & (hours < 18), 200.0, 0.0)
        wind = simple_wind_dataset(pd.date_range("2005-01-01", periods=5, freq="6h"))
        with tempfile.TemporaryDirectory() as directory:
            station_path = Path(directory) / "station.nc"
            wind_path = Path(directory) / "wind.nc"
            station.to_netcdf(station_path)
            wind.to_netcdf(wind_path)
            result = calculate_station_metabolism(
                station_path, wind_path, station=0
            )
        self.assertEqual(set(result), {"monthly", "annual"})


if __name__ == "__main__":
    unittest.main()
