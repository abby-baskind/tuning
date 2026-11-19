import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from roms_tuning.marine_boundary_observations import (
    _utc_datetime,
    _load_nes_lter,
    calculate_density_and_concentration,
    combine_nitrate_nitrite,
    umol_kg_to_mmol_m3,
)


class MarineBoundaryObservationTests(unittest.TestCase):
    def test_nes_lter_uses_flag_one_and_direct_volume_units(self):
        frame = pd.DataFrame(
            {
                "cruise": ["A", "A"], "cast": [1, 1], "niskin": [1, 2],
                "date_time_utc": ["2020-01-01 00:00:00", "2020-01-01 00:01:00"],
                "latitude": [41.0, 41.0], "longitude": [-70.0, -70.0],
                "nearest_station": ["S", "S"], "station_distance": [1.0, 1.0],
                "depth": [5.0, 10.0], "sample_id": [1, 2],
                "replicate": ["a", "a"], "alternate_sample_id": [pd.NA, pd.NA],
                "project_id": ["P", "P"], "nitrate_nitrite": [1.2, 9.9],
                "ammonium": [0.1, 0.2], "phosphate": [0.2, 0.3],
                "silicate": [2.0, 3.0], "flag_nitrate_nitrite": [1, 2],
                "flag_ammonium": [1, 2], "flag_phosphate": [1, 2],
                "flag_silicate": [1, 2],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nes.csv"
            frame.to_csv(path, index=False)
            result = _load_nes_lter(path)

        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result.loc[0, "nox_mmol_m3"], 1.2)
        self.assertTrue(np.isnan(result.loc[0, "density_kg_m3"]))

    def test_utc_parser_accepts_hour_minute_and_hour_minute_second(self):
        frame = pd.DataFrame(
            {
                "year": [2022, 2022],
                "month": [6, 6],
                "day": [1, 1],
                "time": ["1:59", "01:59:30"],
            }
        )

        result = _utc_datetime(
            frame, year="year", month="month", day="day", time="time"
        )

        self.assertEqual(result.dt.hour.tolist(), [1, 1])
        self.assertEqual(result.dt.minute.tolist(), [59, 59])
        self.assertEqual(result.dt.second.tolist(), [0, 30])

    def test_combines_quality_nitrite_and_retains_nitrate_only(self):
        result = combine_nitrate_nitrite(
            pd.Series([5.0, 7.0, 9.0]),
            pd.Series([2, 2, 9]),
            pd.Series([0.2, -999.0, 0.4]),
            pd.Series([2, 9, 2]),
        )

        self.assertAlmostEqual(result.loc[0, "nox_umol_kg"], 5.2)
        self.assertEqual(result.loc[0, "analyte_basis"], "NO3+NO2_derived")
        self.assertAlmostEqual(result.loc[1, "nox_umol_kg"], 7.0)
        self.assertEqual(result.loc[1, "analyte_basis"], "NO3_only")
        self.assertTrue(np.isnan(result.loc[2, "nox_umol_kg"]))

    def test_mass_to_volume_conversion(self):
        converted = umol_kg_to_mmol_m3(10.0, 1025.0)
        self.assertAlmostEqual(converted, 10.25)

    def test_density_uses_reported_pressure_or_derives_it_from_depth(self):
        frame = pd.DataFrame(
            {
                "longitude": [-70.0, -70.0],
                "latitude": [41.0, 41.0],
                "depth_m": [0.0, 50.0],
                "pressure_dbar": [0.0, np.nan],
                "pressure_source": ["surface_assumption", pd.NA],
                "temperature_c": [15.0, 8.0],
                "practical_salinity": [33.0, 34.0],
                "nox_umol_kg": [5.0, 10.0],
            }
        )

        result = calculate_density_and_concentration(frame)

        self.assertEqual(result.loc[0, "pressure_source"], "surface_assumption")
        self.assertEqual(result.loc[1, "pressure_source"], "derived_from_depth")
        self.assertGreater(result.loc[1, "pressure_dbar"], 49.0)
        self.assertTrue(result["density_kg_m3"].between(1000.0, 1100.0).all())
        self.assertTrue(result["nox_mmol_m3"].notna().all())


if __name__ == "__main__":
    unittest.main()
