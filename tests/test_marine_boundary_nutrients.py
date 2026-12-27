import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from roms_tuning.marine_boundary_nutrients import (
    CTDEEP_SOURCE_NAME,
    add_potential_density_and_spiciness,
    apply_time_weighting_to_boundary_weights,
    calculate_time_weight_outside_model_years,
    convert_ctdeep_reported_concentration_to_mg_per_liter,
    load_ctdeep_i2_nutrients_in_mmol_m3,
    load_hurrell_monthly_nao_index,
    load_hurrell_winter_djfm_nao_index,
    share_of_boundary_weight_by_source,
)


class CtdeepConversionTests(unittest.TestCase):
    def test_unit_conversion_to_mg_per_liter(self):
        values = pd.Series([1.0, 1.0, 1000.0, 1000.0, 5.0])
        units = pd.Series(["mg/L", "ppm", "ppb", "ug/L", "furlongs"])
        density = pd.Series([1025.0] * 5)

        result = convert_ctdeep_reported_concentration_to_mg_per_liter(values, units, density)

        self.assertAlmostEqual(result[0], 1.0)
        self.assertAlmostEqual(result[1], 1.025)  # ppm (mg/kg) * 1.025 kg/L
        self.assertAlmostEqual(result[2], 1.0)
        self.assertAlmostEqual(result[3], 1.0)
        self.assertTrue(np.isnan(result[4]))  # unknown units are never passed through

    def test_loader_filters_and_converts_to_mmol_m3(self):
        base = {
            "nondetect_code": 0, "sample_depth_m": 2.0,
            "ctd_temperature_c": np.nan, "ctd_salinity": np.nan,
            "ctd_longitude": -73.0, "LonDeg_numeric": -73.0,
            "ctd_latitude": 41.0, "LatDeg_numeric": 41.0,
            "sample_datetime": "2015-07-01 10:00", "reported_units": "mg/L",
            "ctd_match_status": "within_provisional_limits",
            "CruiseName": "C1", "sample_id": "s",
        }
        rows = [
            {**base, "analyte_code": "NOX_LC", "result_value": 0.140067},  # 10 mmol N m-3
            {**base, "analyte_code": "SIO2_LC", "result_value": 0.600843},  # 10 mmol Si m-3
            {**base, "analyte_code": "DIP", "result_value": 0.1, "nondetect_code": 1},  # non-detect
            {**base, "analyte_code": "NOX_LC", "result_value": 0.1, "ctd_match_status": "no_match"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ctdeep.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            result = load_ctdeep_i2_nutrients_in_mmol_m3(path)

        self.assertEqual(len(result), 2)
        self.assertTrue(result["source"].eq(CTDEEP_SOURCE_NAME).all())
        self.assertAlmostEqual(result["nox_mmol_m3"].dropna().iloc[0], 10.0, places=6)
        self.assertAlmostEqual(result["silicate_mmol_m3"].dropna().iloc[0], 10.0, places=6)


class TimeWeightingTests(unittest.TestCase):
    def test_inside_window_is_one_and_outside_decays(self):
        weights = calculate_time_weight_outside_model_years(
            np.array([1975, 1990, 2005, 2015, 2022, 2037]), 2005, 2022, 15.0
        )
        expected_one_scale = np.exp(-0.5)
        np.testing.assert_allclose(
            weights,
            [np.exp(-0.5 * 4), expected_one_scale, 1.0, 1.0, 1.0, expected_one_scale],
        )

    def test_none_scale_turns_weighting_off(self):
        weights = calculate_time_weight_outside_model_years([1932, 2010], 2005, 2022, None)
        np.testing.assert_allclose(weights, [1.0, 1.0])

    def test_apply_multiplies_every_boundary_weight(self):
        frame = pd.DataFrame({
            "year": [1990, 2010],
            "weight_west": [0.5, 0.5], "weight_east": [1.0, 1.0], "weight_south": [0.0, 0.2],
        })
        result = apply_time_weighting_to_boundary_weights(frame, 2005, 2022, 15.0)
        self.assertAlmostEqual(result.loc[0, "weight_west"], 0.5 * np.exp(-0.5))
        self.assertAlmostEqual(result.loc[1, "weight_south"], 0.2)


class WeightShareTests(unittest.TestCase):
    def test_shares_sum_to_one_per_boundary(self):
        frame = pd.DataFrame({
            "source": ["A", "A", "B", "B"],
            "nox_mmol_m3": [1.0, 1.0, 1.0, np.nan],
            "depth_m": [5.0, 200.0, 5.0, 5.0],
            "weight_west": [1.0, 1.0, 3.0, 9.0],
            "weight_east": [1.0, 1.0, 1.0, 1.0],
            "weight_south": [0.0, 0.0, 0.0, 0.0],
        })
        shares = share_of_boundary_weight_by_source(frame, "nox_mmol_m3", max_depth_m=80)
        self.assertAlmostEqual(shares.loc["A", "west"], 0.25)  # deep row and NaN row excluded
        self.assertAlmostEqual(shares.loc["B", "west"], 0.75)
        self.assertAlmostEqual(shares["east"].sum(), 1.0)
        self.assertAlmostEqual(shares["south"].sum(), 0.0)  # no weight -> zeros, not NaN


class HydrographyTests(unittest.TestCase):
    def test_density_and_spiciness_added_only_with_hydrography(self):
        frame = pd.DataFrame({
            "temperature_c": [10.0, np.nan], "practical_salinity": [32.0, 32.0],
            "depth_m": [10.0, 10.0], "longitude": [-71.0, -71.0], "latitude": [41.0, 41.0],
        })
        result = add_potential_density_and_spiciness(frame)
        self.assertTrue(24.0 < result.loc[0, "sigma0"] < 25.5)
        self.assertTrue(np.isnan(result.loc[1, "sigma0"]))


class NaoLoaderTests(unittest.TestCase):
    def test_monthly_and_djfm_parsing(self):
        monthly_text = (
            " Hurrell Station-Based Monthly NAO Index\n"
            "       Jan   Feb   Mar   Apr   May   Jun   Jul   Aug   Sep   Oct   Nov   Dec\n"
            "2022   0.6   3.1   0.8  -1.9   1.1   1.6   0.5  -0.1  -1.1   0.3   2.0  -4.2\n"
            "2023   1.7   1.0  -1.8  -1.1   1.2  -3.4 -999. -999. -999. -999. -999. -999.\n"
        )
        djfm_text = " Hurrell Station-Based DJFM NAO Index\n2022   1.93\n2023  -0.52\n2024 -999.\n"
        with tempfile.TemporaryDirectory() as directory:
            monthly_path = Path(directory) / "month.txt"
            djfm_path = Path(directory) / "djfm.txt"
            monthly_path.write_text(monthly_text)
            djfm_path.write_text(djfm_text)
            monthly = load_hurrell_monthly_nao_index(monthly_path)
            djfm = load_hurrell_winter_djfm_nao_index(djfm_path)

        self.assertEqual(len(monthly), 18)  # 12 + 6 non-missing months
        december_2022 = monthly[(monthly.year == 2022) & (monthly.month == 12)]["nao"].item()
        self.assertAlmostEqual(december_2022, -4.2)
        self.assertEqual(djfm["year"].tolist(), [2022, 2023])
        self.assertAlmostEqual(djfm["nao_djfm"].iloc[1], -0.52)


if __name__ == "__main__":
    unittest.main()
