import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import xarray as xr

from roms_tuning.marine_boundary_analysis import (
    add_boundary_proximity,
    add_depth_bins,
    collapse_sample_replicates,
    cyclic_interpolate_monthly,
    proximity_weights,
    sampling_location_maximum_nox,
)


class MarineBoundaryAnalysisTests(unittest.TestCase):
    def test_cyclic_month_interpolation_wraps_december_to_january(self):
        climatology = pd.DataFrame(
            {
                "month": [1, 3, 12],
                "depth_bin": ["0–10", "0–10", "0–10"],
                "weighted_mean": [2.0, 6.0, 0.0],
            }
        )
        result = cyclic_interpolate_monthly(
            climatology, value_column="weighted_mean"
        )
        self.assertEqual(len(result), 12)
        self.assertAlmostEqual(result.loc[result.month == 2, "weighted_mean"].iloc[0], 4.0)
        self.assertTrue(result.loc[result.month == 2, "month_interpolated"].iloc[0])

    def test_sampling_locations_use_maximum_across_depths(self):
        frame = pd.DataFrame(
            {
                "longitude": [-70.0, -70.0, -71.0],
                "latitude": [41.0, 41.0, 42.0],
                "depth_m": [5.0, 20.0, 5.0],
                "nox_mmol_m3": [1.0, 4.0, 2.0],
                "source": ["A", "A", "B"],
            }
        )
        result = sampling_location_maximum_nox(frame)
        first = result.loc[result.longitude.round(1) == -70.0].iloc[0]
        self.assertEqual(first.maximum_nox_mmol_m3, 4.0)
        self.assertEqual(first.maximum_depth_m, 20.0)

    def test_depth_bins_include_zero_and_eighty_meters(self):
        result = add_depth_bins(pd.DataFrame({"depth_m": [0.0, 9.9, 10.0, 80.0, 80.1]}))
        labels = result["depth_bin"].astype("string").tolist()
        self.assertEqual(labels[:3], ["0–10", "0–10", "10–20"])
        self.assertEqual(labels[3], "70–80")
        self.assertTrue(pd.isna(labels[4]))

    def test_gaussian_weights_have_cutoff(self):
        weights = proximity_weights([0.0, 50.0, 250.0, 251.0], scale_km=50.0, max_distance_km=250.0)
        self.assertAlmostEqual(weights[0], 1.0)
        self.assertAlmostEqual(weights[1], np.exp(-0.5))
        self.assertGreater(weights[2], 0.0)
        self.assertEqual(weights[3], 0.0)

    def test_boundary_proximity_includes_all_three_open_edges(self):
        grid = xr.Dataset(
            {
                "lon_rho": (("eta_rho", "xi_rho"), [[-71.0, -70.0], [-71.0, -70.0]]),
                "lat_rho": (("eta_rho", "xi_rho"), [[40.0, 40.0], [41.0, 41.0]]),
                "mask_rho": (("eta_rho", "xi_rho"), np.ones((2, 2), dtype=np.int8)),
            }
        )
        observations = pd.DataFrame({"longitude": [-70.5], "latitude": [40.5]})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grid.nc"
            grid.to_netcdf(path)
            result = add_boundary_proximity(observations, path)
        for side in ("west", "east", "south"):
            self.assertIn(f"distance_{side}_km", result)
            self.assertIn(f"weight_{side}", result)

    def test_replicates_collapse_to_median(self):
        frame = pd.DataFrame(
            {
                "source": ["A", "A"],
                "cruise_id": ["C", "C"],
                "station_id": ["S", "S"],
                "datetime_utc": pd.to_datetime(["2020-01-01", "2020-01-01"], utc=True),
                "longitude": [-70.0, -70.0],
                "latitude": [41.0, 41.0],
                "depth_m": [10.0, 10.0],
                "nox_mmol_m3": [2.0, 4.0],
            }
        )
        result = collapse_sample_replicates(frame)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "nox_mmol_m3"], 3.0)
        self.assertEqual(result.loc[0, "replicate_count"], 2)


if __name__ == "__main__":
    unittest.main()
