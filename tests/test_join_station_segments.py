"""Tests for scripts/join_station_segments.py using tiny made-up files."""

import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest

import netCDF4
import numpy as np

from scripts import join_station_segments as joiner

START = 63072000                      # 2007-01-01, seconds since 2005-01-01
RECORDS = 365 * 48 + 1                # a full year, both ends included
NOV03 = 306 * 48                      # record number of Nov 3
NOV07 = 310 * 48


def make_piece(path, first, last, value, bad_record=None):
    """Write records first..last (inclusive), with temp equal to value."""

    with netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("ocean_time", None)
        dataset.createDimension("station", 2)
        times = dataset.createVariable("ocean_time", "f8", ("ocean_time",))
        times.units = "seconds since 2005-01-01 00:00:00"
        times[:] = START + 1800.0 * np.arange(first, last + 1)
        temp = dataset.createVariable("temp", "f4", ("ocean_time", "station"),
                                      zlib=True, complevel=1, fill_value=1e37)
        values = np.full((last - first + 1, 2), value, dtype="f4")
        values[:, 1] = 1e37           # a land station
        if bad_record is not None:
            values[bad_record - first, 0] = np.nan
        temp[:] = values
        dataset.createVariable("dt", "f8", ())[...] = 30.0
    old = path.stat().st_mtime - 3600  # so it does not look like a download
    os.utime(path, (old, old))


class JoinTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.first = self.folder / "ocean_sta_X_2007.nc"
        self.second = self.folder / "ocean_sta_X_2007_Nov03.nc"
        self.third = self.folder / "ocean_sta_X_2007_Nov07.nc"
        self.renamed = self.folder / "ocean_sta_X_2007_Jan01.nc"

    def run_join(self, join=True):
        with contextlib.redirect_stdout(io.StringIO()):
            joiner.process_run(self.folder, "X", join)

    def test_overlap_uses_later_piece_and_drops_blow_up(self):
        make_piece(self.first, 0, NOV03 + 20, 1, bad_record=NOV03 + 20)
        make_piece(self.second, NOV03, NOV07 + 5, 2)
        make_piece(self.third, NOV07, RECORDS - 1, 3)
        original = self.first.read_bytes()
        self.run_join()
        self.assertEqual(self.renamed.read_bytes(), original)
        with netCDF4.Dataset(self.first) as joined:
            temp = joined["temp"][:]
            self.assertEqual(len(temp), RECORDS)
            self.assertTrue(np.all(temp[:NOV03, 0] == 1))
            self.assertTrue(np.all(temp[NOV03:NOV07, 0] == 2))
            self.assertTrue(np.all(temp[NOV07:, 0] == 3))
            self.assertTrue(temp.mask[:, 1].all())
        with self.assertRaisesRegex(RuntimeError, "already joined"):
            self.run_join()

    def assert_refuses(self, message):
        before = sorted(self.folder.iterdir())
        with self.assertRaisesRegex(RuntimeError, message):
            self.run_join()
        self.assertEqual(sorted(self.folder.iterdir()), before)

    def test_gap_is_refused(self):
        make_piece(self.first, 0, NOV03 - 3, 1)
        make_piece(self.second, NOV03, NOV07, 2)
        make_piece(self.third, NOV07, RECORDS - 1, 3)
        self.assert_refuses("gap")

    def test_kept_blow_up_is_refused(self):
        make_piece(self.first, 0, NOV03 - 1, 1, bad_record=NOV03 - 1)
        make_piece(self.second, NOV03, NOV07, 2)
        make_piece(self.third, NOV07, RECORDS - 1, 3)
        self.assert_refuses("unrealistic temp")

    def test_unfinished_download_is_refused(self):
        make_piece(self.first, 0, NOV03, 1)
        make_piece(self.second, NOV03, NOV07, 2)
        make_piece(self.third, NOV07, RECORDS - 1, 3)
        with self.third.open("r+b") as handle:
            handle.truncate(self.third.stat().st_size // 2)
        os.utime(self.third, (1, 1))
        self.assert_refuses("incomplete download")

    def test_check_only_changes_nothing(self):
        make_piece(self.first, 0, NOV03, 1)
        make_piece(self.second, NOV03, NOV07, 2)
        make_piece(self.third, NOV07, RECORDS - 1, 3)
        before = sorted(self.folder.iterdir())
        self.run_join(join=False)
        self.assertEqual(sorted(self.folder.iterdir()), before)


if __name__ == "__main__":
    unittest.main()
