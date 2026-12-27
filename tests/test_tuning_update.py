"""Tests for recurring tuning-update selection and provenance helpers."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from roms_tuning import tuning_update as update


class TuningUpdateTests(unittest.TestCase):

    def test_origin_group_identifies_dave_and_major_workflows(self):
        self.assertEqual(update.origin_group("Dave4_2005", "Historical archive"), "Dave")
        self.assertEqual(update.origin_group("CB2E1_150", "Canonical nitrogen TPE"), "Canonical nitrogen")
        self.assertEqual(update.origin_group("GPR_133", "GP"), "GP")
        self.assertEqual(update.origin_group("LHS_7", "Historical archive"), "LHS")

    def test_pareto_mask_marks_only_nondominated_rows(self):
        frame = pd.DataFrame({
            "Canonical Cost": [1.0, 2.0, 1.5, 3.0],
            "Canonical Bottom pH Objective": [2.0, 1.0, 1.5, 3.0],
        })
        self.assertEqual(update.pareto_mask(frame).tolist(), [True, True, True, False])

    def test_compact_selection_includes_extremes_recent_and_pinned(self):
        frame = pd.DataFrame({
            "Run Name": ["old_cost", "old_ph", "CB2E1_1", "CB2E1_2", "pinned"],
            "Canonical Cost": [1.0, 3.0, 1.8, 1.7, 2.5],
            "Canonical Bottom pH Objective": [2.0, .5, 1.1, 1.2, 1.4],
            "Trial Number": [1, 2, 3, 4, 0],
        })
        selected = update.select_comparison_runs(frame, pinned=["pinned"], recent_count=1)
        names = set(selected["Run Name"])
        self.assertTrue({"old_cost", "old_ph", "CB2E1_2", "pinned"}.issubset(names))

    def test_disabled_figure_saving_creates_nothing(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "new" / "figure.png"
            figure = plt.figure()
            update.save_figure(figure, output, enabled=False)
            plt.close(figure)
            self.assertFalse(output.exists())
            self.assertFalse(output.parent.exists())

    def test_run_colors_remain_unique_for_larger_update_lists(self):
        names = [f"run_{index}" for index in range(16)]
        colors = update.run_color_map(names)
        self.assertEqual(list(colors), names)
        self.assertEqual(len({tuple(color) for color in colors.values()}), len(names))

    def test_pooled_no3_rmse_uses_observation_counts(self):
        components = pd.DataFrame([
            {"Run Name": "run", "component": "surface_no3", "status": "calculated",
             "rmse": 2.0, "observation_count": 75},
            {"Run Name": "run", "component": "bottom_no3", "status": "calculated",
             "rmse": 4.0, "observation_count": 25},
        ])
        result = update.pooled_no3_rmse(components)
        self.assertAlmostEqual(result.at[0, "Pooled NO3 RMSE"], np.sqrt(7.0))

    def test_continuation_files_keep_original_cohort_names(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "D13_2006.nc").touch()
            files = update.continuation_cost_files(
                ["D13_2005", "CB2E1_152"], root, target_year=2006
            )
            self.assertEqual(files, {"D13_2005": root / "D13_2006.nc"})

    def test_monthly_rmse_uses_all_jointly_finite_station_pairs(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.nc"
            dataset = xr.Dataset(
                {
                    "obs": (("Site", "Depth", "Day"), [[[1.0, 2.0]], [[3.0, np.nan]]]),
                    "mod": (("Site", "Depth", "Day"), [[[2.0, 4.0]], [[4.0, 8.0]]]),
                },
                coords={"Site": ["A", "B"], "Depth": ["Bottom"], "Day": [1, 32]},
                attrs={"year": 2005},
            )
            dataset.to_netcdf(path)
            result = update.monthly_rmse_tables(
                {"run": path},
                {"bottom": {"observation": "obs", "model": "mod", "depth": "Bottom"}},
            )["bottom"]
            self.assertAlmostEqual(result["rmse"].at["run", 1], 1.0)
            self.assertAlmostEqual(result["rmse"].at["run", 2], 2.0)
            self.assertEqual(result["count"].at["run", 1], 2)
            self.assertEqual(result["count"].at["run", 2], 1)

    def test_station_run_discovery_is_chronological_and_run_specific(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (
                "ocean_sta_OPTUNA_66_2007.nc",
                "ocean_sta_OPTUNA_66_2005.nc",
                "ocean_sta_OTHER_2006.nc",
            ):
                (root / name).touch()
            files = update.discover_station_run_files("OPTUNA_66", root)
            self.assertEqual(list(files), [2005, 2007])
            self.assertTrue(files[2005].name.endswith("OPTUNA_66_2005.nc"))

    def test_monthly_means_weight_daily_values_equally(self):
        daily = pd.DataFrame({
            "Date": pd.to_datetime(["2005-01-01", "2005-01-02", "2005-02-01"]),
            "Depth": ["Surface", "Surface", "Surface"],
            "temperature": [1.0, 3.0, 10.0],
            "oxygen": [2.0, np.nan, 8.0],
        })
        monthly = update.monthly_means_from_daily(daily)
        january = monthly.loc[monthly["Month"].eq(pd.Timestamp("2005-01-01"))].iloc[0]
        self.assertEqual(january["temperature"], 2.0)
        self.assertEqual(january["temperature_day_count"], 2)
        self.assertEqual(january["oxygen"], 2.0)
        self.assertEqual(january["oxygen_day_count"], 1)

    def test_focus_chlorophyll_observations_filter_site_and_year(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "chlorophyll.csv"
            pd.DataFrame({
                "date": ["2005-06-01", "2005-06-01", "2008-06-01"],
                "site": ["GB", "BR", "GB"],
                "Chl [ug/l]": [4.5, 8.0, 2.0],
                "Lat": [41.6, 41.7, 41.6],
                "Lon": [-71.4, -71.3, -71.4],
            }).to_csv(path, index=False)

            result = update.load_focus_chlorophyll_observations(
                path, [2005], site="GB"
            )

            self.assertEqual(result.columns.tolist(), ["Date", "Depth", "chlorophyll"])
            self.assertEqual(len(result), 1)
            self.assertEqual(result.at[0, "Depth"], "Surface")
            self.assertEqual(result.at[0, "chlorophyll"], 4.5)


if __name__ == "__main__":
    unittest.main()
