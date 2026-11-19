import tempfile
from pathlib import Path
import unittest

import pandas as pd

from roms_tuning.marine_boundary_particulates import (
    MODEL_CN_MOLAR_RATIO,
    _load_nes_lter,
)


class MarineBoundaryParticulateTests(unittest.TestCase):
    def test_nes_loader_uses_flag_one_and_direct_micromolar_units(self):
        frame = pd.DataFrame(
            {
                "cruise": ["A", "A"], "cast": [1, 1], "niskin": [1, 2],
                "date_time_utc": ["2020-01-01", "2020-01-02"],
                "latitude": [41.0, 41.0], "longitude": [-70.0, -70.0],
                "depth": [5.0, 10.0], "replicate": ["a", "a"],
                "POC_micromolar": [16.92, 99.0], "PON_micromolar": [2.0, 11.0],
                "POC_microg_perL": [203.2, 1189.1], "PON_microg_perL": [28.0, 154.0],
                "C_to_N_molar_ratio": [MODEL_CN_MOLAR_RATIO, 9.0],
                "C_quality_flag": [1, 3], "N_quality_flag": [1, 3],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "particulates.csv"
            frame.to_csv(path, index=False)
            result = _load_nes_lter(path)

        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result.loc[0, "poc_mmol_m3"], 16.92)
        self.assertAlmostEqual(result.loc[0, "pon_mmol_m3"], 2.0)
        self.assertAlmostEqual(result.loc[0, "observed_cn_molar"], MODEL_CN_MOLAR_RATIO)


if __name__ == "__main__":
    unittest.main()
