#!/usr/bin/env python3
"""Join the station-file pieces of a run that blew up and was restarted.

D12 and D13 each blew up twice in 2007, so each has three station files:

    ocean_sta_D12_2007.nc         first piece (from Jan 1 to the first blow-up)
    ocean_sta_D12_2007_Nov03.nc   after the first restart
    ocean_sta_D12_2007_Nov07.nc   after the second restart

Check the pieces without changing anything (do this first):

    python scripts/join_station_segments.py D12 D13

Join them:

    python scripts/join_station_segments.py D12 D13 --join

Joining renames the first piece to ocean_sta_D12_2007_Jan01.nc and creates a
new full-year ocean_sta_D12_2007.nc. All three pieces are kept.

How it works
------------
* Where two pieces cover the same time, the LATER piece is used, because that
  is the run that kept going. This also drops the end of the earlier piece,
  where the blow-up happened.
* It stops if the joined year would have a gap, an uneven time step, or
  unrealistic values.
* The new file is written under a temporary name and compared with the pieces
  before anything is renamed.
"""

import argparse
from pathlib import Path
import sys
import time

import netCDF4
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from roms_tuning.paths import load_project_paths

# ---------------------------------------------------------------- settings ---

YEAR = 2008
FIRST_PIECE_LABEL = "Jan01"             # new label for the original first piece
RESTART_LABELS = ["Dec31"]     # must be in time order
TIME_STEP = 1800                        # seconds between station records

# Values outside these limits are treated as a blow-up.
REALISTIC_LIMITS = {
    "zeta": (-10, 10),    # m
    "u": (-10, 10),       # m/s
    "v": (-10, 10),       # m/s
    "temp": (-5, 45),     # deg C
    "salt": (-2, 50),
}

LAND_VALUE = 1e36         # ROMS fills land points with 1e37
RECORDS_PER_BLOCK = 500   # how many time records to copy at once
STILL_COPYING = 120       # seconds; a file changed this recently may be downloading


# ----------------------------------------------------------- find and read ---

def find_pieces(folder, run):
    """Return (the three piece paths, the path for the joined file)."""

    joined = folder / f"ocean_sta_{run}_{YEAR}.nc"
    renamed_first = folder / f"ocean_sta_{run}_{YEAR}_{FIRST_PIECE_LABEL}.nc"

    if joined.exists() and renamed_first.exists():
        raise RuntimeError(
            f"{renamed_first.name} and {joined.name} both exist, "
            "so this run looks already joined"
        )
    first = renamed_first if renamed_first.exists() else joined
    pieces = [first] + [
        folder / f"ocean_sta_{run}_{YEAR}_{label}.nc" for label in RESTART_LABELS
    ]

    for path in pieces:
        if not path.exists():
            raise RuntimeError(f"{path.name} is not there yet")
        if time.time() - path.stat().st_mtime < STILL_COPYING:
            raise RuntimeError(f"{path.name} may still be downloading; try again soon")
    return pieces, joined


def open_piece(path):
    """Open a piece so that values are read exactly as stored."""

    try:
        dataset = netCDF4.Dataset(path)
    except OSError as error:
        raise RuntimeError(f"{path.name} cannot be opened; incomplete download? ({error})")
    dataset.set_auto_maskandscale(False)
    return dataset


def read_times(dataset):
    """Return ocean_time in whole seconds."""

    return np.rint(dataset["ocean_time"][:]).astype("int64")


def date_text(dataset, seconds):
    return str(netCDF4.num2date(seconds, dataset["ocean_time"].units))


# ------------------------------------------------------------------ checks ---

def choose_records(all_times):
    """Return how many records to keep from the start of each piece.

    A piece is used until the next piece starts.
    """

    keep = []
    for number, times in enumerate(all_times):
        if len(times) == 0 or np.any(np.diff(times) <= 0):
            raise RuntimeError(f"piece {number + 1} has missing or out-of-order times")
        if number + 1 < len(all_times):
            count = int(np.searchsorted(times, all_times[number + 1][0]))
            if count == 0:
                raise RuntimeError(f"piece {number + 1} starts after the piece that follows it")
            keep.append(count)
        else:
            keep.append(len(times))
    return keep


def check_same_layout(datasets, paths):
    """Stop if the pieces differ in time units, stations, or variables."""

    first = datasets[0]
    for dataset, path in zip(datasets[1:], paths[1:]):
        if dataset["ocean_time"].units != first["ocean_time"].units:
            raise RuntimeError(f"{path.name} uses different time units")
        if set(dataset.variables) != set(first.variables):
            different = sorted(set(dataset.variables) ^ set(first.variables))
            raise RuntimeError(f"{path.name} has different variables: {different}")
        for name, variable in first.variables.items():
            other = dataset[name]
            if (other.dtype, other.dimensions) != (variable.dtype, variable.dimensions):
                raise RuntimeError(f"{path.name}: {name} is stored differently")
        for name, size in first.dimensions.items():
            if name != "ocean_time" and len(dataset.dimensions[name]) != len(size):
                raise RuntimeError(f"{path.name}: dimension {name} has a different size")
        for name in ("lon_rho", "lat_rho", "h"):
            if name in first.variables and not np.array_equal(first[name][:], dataset[name][:]):
                raise RuntimeError(f"{path.name} has different stations ({name} differs)")


def report_changed_settings(datasets, paths):
    """Print model settings, such as dt, that changed after a restart."""

    first = datasets[0]
    for dataset, path in zip(datasets[1:], paths[1:]):
        for name, variable in first.variables.items():
            if "ocean_time" in variable.dimensions:
                continue
            old, new = variable[...], dataset[name][...]
            if not np.array_equal(old, new):
                if np.size(old) == 1:
                    print(f"  setting changed in {path.name}: {name} {old} -> {new}")
                else:
                    print(f"  setting changed in {path.name}: {name} (array)")


def check_full_year(dataset, times):
    """Stop unless the joined times cover the whole year with no gaps."""

    wrong = np.flatnonzero(np.diff(times) != TIME_STEP)
    if len(wrong):
        i = wrong[0]
        raise RuntimeError(
            f"gap or uneven step between {date_text(dataset, times[i])} "
            f"and {date_text(dataset, times[i + 1])}"
        )
    start, end = date_text(dataset, times[0]), date_text(dataset, times[-1])
    if start != f"{YEAR}-01-01 00:00:00" or end != f"{YEAR + 1}-01-01 00:00:00":
        raise RuntimeError(f"joined file would not cover all of {YEAR}: {start} to {end}")


def check_realistic(dataset, path, count):
    """Stop if any record we plan to keep looks like a blow-up."""

    for name, (low, high) in REALISTIC_LIMITS.items():
        if name not in dataset.variables:
            continue
        for start in range(0, count, RECORDS_PER_BLOCK):
            stop = min(start + RECORDS_PER_BLOCK, count)
            values = dataset[name][start:stop]
            water = ~(values >= LAND_VALUE) | np.isinf(values)
            bad = water & ~((values >= low) & (values <= high))
            if bad.any():
                record = start + int(np.argwhere(bad)[0][0])
                when = date_text(dataset, read_times(dataset)[record])
                raise RuntimeError(f"{path.name}: unrealistic {name} at {when}")


# ----------------------------------------------------------------- joining ---

def write_joined(datasets, paths, keep, output_path):
    """Write the chosen records from every piece to output_path."""

    first = datasets[0]
    with netCDF4.Dataset(output_path, "w", format=first.data_model) as output:
        # Global attributes come from the first piece, plus a note about the join.
        output.setncatts({name: first.getncattr(name) for name in first.ncattrs()})
        output.joined_from = "; ".join(
            f"{path.name}: {date_text(dataset, read_times(dataset)[0])} to "
            f"{date_text(dataset, read_times(dataset)[count - 1])}"
            for dataset, path, count in zip(datasets, paths, keep)
        )
        output.joined_note = (
            "Joined by join_station_segments.py. Global attributes and fixed "
            "settings (dt, ntimes, ...) are from the first piece."
        )

        for name, dimension in first.dimensions.items():
            output.createDimension(name, None if dimension.isunlimited() else len(dimension))

        # Create every variable with the same compression and chunks as ROMS used.
        for name, variable in first.variables.items():
            filters = variable.filters() or {}
            chunks = variable.chunking()
            new = output.createVariable(
                name,
                variable.dtype,
                variable.dimensions,
                zlib=filters.get("zlib", False),
                shuffle=filters.get("shuffle", False),
                complevel=filters.get("complevel", 1),
                chunksizes=None if chunks in (None, "contiguous") else chunks,
                fill_value=getattr(variable, "_FillValue", None),
            )
            new.setncatts(
                {key: variable.getncattr(key) for key in variable.ncattrs() if key != "_FillValue"}
            )
        output.set_auto_maskandscale(False)

        for name, variable in first.variables.items():
            if "ocean_time" not in variable.dimensions:
                output[name][...] = variable[...]
                continue
            position = 0
            for dataset, count in zip(datasets, keep):
                for start in range(0, count, RECORDS_PER_BLOCK):
                    stop = min(start + RECORDS_PER_BLOCK, count)
                    output[name][position:position + stop - start] = dataset[name][start:stop]
                    position += stop - start


def check_joined(datasets, keep, output_path):
    """Compare every value in the joined file with the pieces."""

    with open_piece(output_path) as output:
        if len(output.dimensions["ocean_time"]) != sum(keep):
            raise RuntimeError("joined file has the wrong number of records")
        for name, variable in datasets[0].variables.items():
            if "ocean_time" not in variable.dimensions:
                same = variable[...].tobytes() == output[name][...].tobytes()
                if not same:
                    raise RuntimeError(f"joined file does not match the first piece: {name}")
                continue
            position = 0
            for dataset, count in zip(datasets, keep):
                for start in range(0, count, RECORDS_PER_BLOCK):
                    stop = min(start + RECORDS_PER_BLOCK, count)
                    original = dataset[name][start:stop]
                    copied = output[name][position:position + stop - start]
                    if original.tobytes() != copied.tobytes():
                        raise RuntimeError(f"joined file does not match the pieces: {name}")
                    position += stop - start


def process_run(folder, run, join):
    """Check one run and, if asked, join it."""

    print(f"\n{run}")
    paths, joined_path = find_pieces(folder, run)
    datasets = []
    try:
        for path in paths:
            datasets.append(open_piece(path))

        check_same_layout(datasets, paths)
        all_times = [read_times(dataset) for dataset in datasets]
        keep = choose_records(all_times)

        for dataset, path, times, count in zip(datasets, paths, all_times, keep):
            print(f"  {path.name}: {date_text(dataset, times[0])} to {date_text(dataset, times[-1])}")
            print(f"    using {count} of {len(times)} records, "
                  f"through {date_text(dataset, times[count - 1])}")

        report_changed_settings(datasets, paths)
        kept_times = np.concatenate([t[:count] for t, count in zip(all_times, keep)])
        check_full_year(datasets[0], kept_times)
        for dataset, path, count in zip(datasets, paths, keep):
            check_realistic(dataset, path, count)
        print(f"  checks passed: {len(kept_times)} records, all of {YEAR}")

        if not join:
            print("  nothing changed (add --join to join them)")
            return

        temporary = folder / f"ocean_sta_{run}_{YEAR}_joining.tmp"
        print("  writing the joined file ...")
        write_joined(datasets, paths, keep, temporary)
        print("  comparing it with the pieces ...")
        check_joined(datasets, keep, temporary)
    finally:
        for dataset in datasets:
            dataset.close()

    # Only now touch the original: rename it, then move the new file into place.
    if paths[0] == joined_path:
        renamed_first = folder / f"ocean_sta_{run}_{YEAR}_{FIRST_PIECE_LABEL}.nc"
        joined_path.rename(renamed_first)
        print(f"  renamed the first piece to {renamed_first.name}")
    temporary.rename(joined_path)
    print(f"  created {joined_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Join restarted ROMS station files.")
    parser.add_argument("runs", nargs="+", help="run names, for example D12 D13")
    parser.add_argument("--join", action="store_true", help="join the files, not just check them")
    parser.add_argument("--folder", type=Path, help="default: cost_root in local_paths.toml")
    options = parser.parse_args()
    folder = options.folder or load_project_paths().cost_root

    failed = False
    for run in options.runs:
        try:
            process_run(folder, run, options.join)
        except RuntimeError as error:
            print(f"  STOPPED: {error}")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
