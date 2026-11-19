import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import xarray as xr

from roms_tuning.marine_boundary_no3 import candidate_no3_array


class MarineBoundaryNO3Tests(unittest.TestCase):
    def test_candidate_preserves_horizontal_ratio_at_equal_depth(self):
        labels = [f"{left}–{right}" for left, right in zip(range(0, 80, 10), range(10, 90, 10))]
        scaling = pd.DataFrame(
            [
                {"boundary": "south", "month": month, "depth_bin": label, "scale_factor": 2.0}
                for month in range(1, 13)
                for label in labels
            ]
        )
        current = np.array([[[1.0, 3.0], [2.0, 6.0]]])
        boundary = xr.Dataset(
            {
                "NO3_south": (("NO3_time", "s_rho", "xi_rho"), current),
                "NO3_time": ("NO3_time", pd.to_datetime(["2000-01-15"])),
                "s_rho": ("s_rho", [-0.75, -0.25]),
                "Cs_r": ("s_rho", [-0.75, -0.25]),
                "hc": 5.0,
                "Vtransform": 2,
            }
        )
        grid = xr.Dataset(
            {
                "h": (("eta_rho", "xi_rho"), [[40.0, 40.0]]),
                "mask_rho": (("eta_rho", "xi_rho"), [[1, 1]]),
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            boundary_path = Path(directory) / "boundary.nc"
            grid_path = Path(directory) / "grid.nc"
            boundary.to_netcdf(boundary_path)
            grid.to_netcdf(grid_path)
            result = candidate_no3_array(scaling, boundary_path, grid_path, side="south")
        np.testing.assert_allclose(result, current * 2.0)
        np.testing.assert_allclose(result[0, :, 1] / result[0, :, 0], [3.0, 3.0])


if __name__ == "__main__":
    unittest.main()
