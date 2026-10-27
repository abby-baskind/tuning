import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from roms_tuning.independent_validation_core import (
    _expected_local_records,
    audit_nbc_unit_conversions,
    calculate_metrics,
    discover_run_family,
    interpolate_profile_to_observation_depth,
    nearest_time_indices,
    prepare_carbon_observations,
    prepare_nbc_observations,
    weighted_median,
)


class RunDiscoveryTests(unittest.TestCase):
    def test_discovery_uses_exact_run_family_name(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (
                "ocean_sta_OPTUNA_66_2005.nc",
                "ocean_sta_OPTUNA_66_2006.nc",
                "ocean_sta_OPTUNA_66_CONTROL_2005.nc",
            ):
                (root / name).touch()
            found = discover_run_family("OPTUNA_66", root)
            self.assertEqual([item.year for item in found], [2005, 2006])


class TimeMatchingTests(unittest.TestCase):
    def test_nearest_time_chooses_earlier_for_exact_tie(self):
        model = pd.date_range("2005-01-01", periods=3, freq="30min", tz="UTC")
        observations = pd.DatetimeIndex([pd.Timestamp("2005-01-01 00:15", tz="UTC")])
        indices, offsets, accepted = nearest_time_indices(
            model, observations, pd.Timedelta(minutes=15)
        )
        self.assertEqual(indices.tolist(), [0])
        self.assertEqual(offsets.tolist(), [-15.0])
        self.assertEqual(accepted.tolist(), [True])

    def test_dst_days_have_expected_half_hour_counts(self):
        timezone = "America/New_York"
        self.assertEqual(_expected_local_records(pd.Timestamp("2005-02-01"), timezone), 48)
        self.assertEqual(_expected_local_records(pd.Timestamp("2005-04-03"), timezone), 46)
        self.assertEqual(_expected_local_records(pd.Timestamp("2005-10-30"), timezone), 50)


class DepthMatchingTests(unittest.TestCase):
    def setUp(self):
        self.depths = [9.0, 5.0, 1.0]  # Input order deliberately runs bottom to surface.
        self.values = [90.0, 50.0, 10.0]

    def test_surface_clamping(self):
        result = interpolate_profile_to_observation_depth(
            self.depths, self.values, 0.5, 10.0, 0.5
        )
        self.assertEqual(result["depth_match_method"], "surface_clamped")
        self.assertEqual(result["model_value"], 10.0)

    def test_vertical_interpolation(self):
        result = interpolate_profile_to_observation_depth(
            self.depths, self.values, 3.0, 10.0, 0.5
        )
        self.assertEqual(result["depth_match_method"], "vertically_interpolated")
        self.assertAlmostEqual(result["model_value"], 30.0)

    def test_bottom_clamping_within_seabed_tolerance(self):
        result = interpolate_profile_to_observation_depth(
            self.depths, self.values, 10.4, 10.0, 0.5
        )
        self.assertEqual(result["depth_match_method"], "bottom_clamped")
        self.assertEqual(result["model_value"], 90.0)

    def test_observation_too_far_below_seabed_is_excluded(self):
        result = interpolate_profile_to_observation_depth(
            self.depths, self.values, 10.6, 10.0, 0.5
        )
        self.assertFalse(result["depth_included"])
        self.assertEqual(result["depth_exclusion_reason"], "observation_below_model_bottom")


class MetricTests(unittest.TestCase):
    def test_metrics_use_joint_finite_pairs(self):
        result = calculate_metrics([1.0, 3.0, np.nan], [1.0, 2.0, 5.0])
        self.assertEqual(result["n"], 2)
        self.assertAlmostEqual(result["bias"], 0.5)
        self.assertAlmostEqual(result["mae"], 0.5)

    def test_weighted_median_gives_replicate_group_equal_total_weight(self):
        # The first two values are replicates from one event and together have
        # the same total weight as the third value from a separate event.
        result = weighted_median([10.0, 12.0, 30.0], [0.5, 0.5, 1.0])
        self.assertEqual(result, 12.0)


class ObservationPreparationTests(unittest.TestCase):
    def test_nbc_units_are_recalculated_from_elemental_ppb(self):
        frame = pd.DataFrame(
            {
                "Collection Date": ["2005-06-01"],
                "Collection Time": ["10:00:00"],
                "NO3+NO2 (ppb-N)": [28.0134],
                "Nitrite (ppb-N)": [14.0067],
                "NH3 (ppb-N)": [7.00335],
                "Ortho-Phosphate (ppb-P)": [30.973761998],
                "Silicate (ppb-Si)": [56.17],
                "Temp (°C)": [20.0],
                "Salinity (ppt)": [25.0],
                "Chl a (ug/L)": [4.0],
                "Depth (meters)": [0.5],
                "Lat": [41.7],
                "Lon": [-71.3],
                "Station": ["Example"],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nbc.csv"
            frame.to_csv(path, index=False)
            result = prepare_nbc_observations(
                path,
                [2005],
                {"nitrogen": 14.0067, "phosphorus": 30.973761998, "silicon": 28.085},
            )
        self.assertAlmostEqual(result.loc[0, "observed_nox"], 2.0)
        self.assertAlmostEqual(result.loc[0, "observed_nitrate"], 1.0)
        self.assertAlmostEqual(result.loc[0, "observed_ammonia"], 0.5)
        self.assertAlmostEqual(result.loc[0, "observed_phosphate"], 1.0)
        self.assertAlmostEqual(result.loc[0, "observed_silicate"], 2.0)

    def test_nbc_conversion_audit_reports_supplied_atomic_weight(self):
        frame = pd.DataFrame(
            {
                "NO3+NO2 (ppb-N)": [14.001],
                "NO3+NO2 (mmolN m-3)": [1.0],
                "Nitrite (ppb-N)": [14.001],
                "Nitrite (mmolN m-3)": [1.0],
                "NH3 (ppb-N)": [14.001],
                "NH3 (mmolN m-3)": [1.0],
                "Ortho-Phosphate (ppb-P)": [30.974],
                "Orthophosphate (mmolP m-3)": [1.0],
                "Silicate (ppb-Si)": [28.075],
                "Silicate (mmolSi m-3)": [1.0],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nbc.csv"
            frame.to_csv(path, index=False)
            audit = audit_nbc_unit_conversions(
                path,
                {"nitrogen": 14.0067, "phosphorus": 30.973761998, "silicon": 28.085},
            )
        nitrogen = audit.loc[audit["analyte"].eq("NO3+NO2")].iloc[0]
        self.assertAlmostEqual(nitrogen["inferred_supplied_atomic_weight_median"], 14.001)
        self.assertGreater(nitrogen["maximum_relative_difference"], 0)

    def test_carbon_replicates_are_preserved_and_qc_is_analyte_specific(self):
        frame = pd.DataFrame(
            {
                "Sample Name": ["A", "B", "bad"],
                "DateTime": ["2022-05-01 07:30", "2022-05-01 07:30", "2022-05-02 07:30"],
                "Depth [m]": [0, 0, 7],
                "TA [uM]": [2000.0, 2002.0, 2600.0],
                "TA Temperature [C]": [20.0, 20.0, 20.0],
                "DIC [uM]": [1900.0, 1902.0, 1800.0],
                "DIC Temperature [C]": [20.0, 20.0, 50.0],
                "possible_duplicate": [True, True, False],
                "COMPLETE": [True, True, True],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "carbon.csv"
            frame.to_csv(path, index=False)
            included, excluded = prepare_carbon_observations(
                path,
                {
                    "maximum_dic_umol_l": 2500,
                    "maximum_ta_umol_l": 2500,
                    "maximum_temperature_c": 45,
                },
            )
        replicates = included.loc[
            included["sample_name"].isin(["A", "B"])
            & included["variable_key"].eq("dic")
        ]
        self.assertEqual(len(replicates), 2)
        self.assertTrue((replicates["replicate_count"] == 2).all())
        self.assertTrue((replicates["replicate_weight"] == 0.5).all())
        self.assertEqual(len(excluded), 2)
        self.assertEqual(
            set(excluded["reason"]),
            {"value_above_qc_maximum", "measurement_temperature_above_qc_maximum"},
        )


if __name__ == "__main__":
    unittest.main()

