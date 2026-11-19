import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import xarray as xr

from roms_tuning.marine_boundary_detritus import (
    candidate_detritus_array,
    detritus_from_total_pon,
)


class MarineBoundaryDetritusTests(unittest.TestCase):
    def test_candidate_subtracts_living_pon_and_retains_floor(self):
        result = detritus_from_total_pon(
            [2.0, 0.10, np.nan],
            [0.092, 0.092, 0.092],
            floor=0.04,
        )
        np.testing.assert_allclose(result[:2], [1.908, 0.04])
        self.assertTrue(np.isnan(result[2]))

    def test_candidate_array_changes_only_wet_cells_by_month_and_depth(self):
        labels = [f"{left}–{right}" for left, right in zip(range(0, 80, 10), range(10, 90, 10))]
        climatology = pd.DataFrame(
            [
                {
                    "boundary": "south",
                    "month": month,
                    "depth_bin": label,
                    "candidate_detritus_mmol_n_m3": month + index,
                }
                for month in range(1, 13)
                for index, label in enumerate(labels)
            ]
        )
        boundary = xr.Dataset(
            {
                "detritus_south": (("NO3_time", "s_rho", "xi_rho"), np.full((2, 2, 2), 0.04)),
                "NO3_time": ("NO3_time", pd.to_datetime(["2000-01-15", "2000-02-15"])),
                "s_rho": ("s_rho", [-0.75, -0.25]),
                "Cs_r": ("s_rho", [-0.75, -0.25]),
                "hc": 5.0,
                "Vtransform": 2,
            }
        )
        grid = xr.Dataset(
            {
                "h": (("eta_rho", "xi_rho"), [[40.0, 40.0]]),
                "mask_rho": (("eta_rho", "xi_rho"), [[1, 0]]),
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            boundary_path = Path(directory) / "boundary.nc"
            grid_path = Path(directory) / "grid.nc"
            boundary.to_netcdf(boundary_path)
            grid.to_netcdf(grid_path)
            result = candidate_detritus_array(
                climatology, boundary_path, grid_path, side="south"
            )
        self.assertTrue(np.all(result[:, :, 0] > 0.04))
        np.testing.assert_allclose(result[:, :, 1], 0.04)
        self.assertFalse(np.allclose(result[0, :, 0], result[1, :, 0]))


if __name__ == "__main__":
    unittest.main()
