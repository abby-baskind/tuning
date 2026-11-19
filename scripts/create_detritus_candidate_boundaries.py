#!/usr/bin/env python3
"""Clone annual boundary files and apply the approved detritus candidate."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from roms_tuning.marine_boundary_detritus import (  # noqa: E402
    build_candidate_detritus_climatology,
    observation_support_by_boundary,
    update_detritus_variables_in_place,
)
from roms_tuning.marine_boundary_particulates import load_particulate_observations  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--observation-root", type=Path, required=True)
    parser.add_argument("--pattern", default="bry_*_Baskind_TS.nc")
    parser.add_argument(
        "--copy-mode",
        choices=("clone", "copy"),
        default="clone",
        help="Use APFS copy-on-write cloning by default; 'copy' makes full copies.",
    )
    return parser.parse_args()


def copy_boundary(source: Path, destination: Path, mode: str) -> None:
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {destination}")
    if mode == "clone":
        subprocess.run(["cp", "-c", str(source), str(destination)], check=True)
    else:
        shutil.copy2(source, destination)


def main() -> None:
    args = parse_args()
    sources = sorted(args.source_dir.glob(args.pattern))
    if not sources:
        raise FileNotFoundError(f"No files matching {args.pattern!r} in {args.source_dir}")
    if not args.grid.is_file():
        raise FileNotFoundError(args.grid)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    observations, inventory = load_particulate_observations(args.observation_root)
    reference = sources[0]
    candidate = build_candidate_detritus_climatology(observations, reference, args.grid)
    support = observation_support_by_boundary(observations, args.grid)

    audit_rows = []
    for source in sources:
        destination = args.output_dir / source.name
        print(f"Creating {destination.name}", flush=True)
        copy_boundary(source, destination, args.copy_mode)
        audit_rows.append(update_detritus_variables_in_place(destination, candidate, args.grid))

    audit = pd.concat(audit_rows, ignore_index=True)
    inventory.to_csv(args.output_dir / "particulate_source_inventory.csv", index=False)
    support.to_csv(args.output_dir / "boundary_observation_support.csv", index=False)
    candidate.to_csv(args.output_dir / "detritus_candidate_climatology.csv", index=False)
    audit.to_csv(args.output_dir / "detritus_candidate_file_audit.csv", index=False)
    print(f"Created and verified {len(sources)} boundary files in {args.output_dir}")


if __name__ == "__main__":
    main()
