#!/usr/bin/env python3
"""Clone one boundary file and apply the horizontal-gradient-preserving NO3 candidate."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from roms_tuning.marine_boundary_no3 import (  # noqa: E402
    build_no3_scaling_climatology,
    nox_observation_support_by_boundary,
    update_no3_variables_in_place,
)
from roms_tuning.marine_boundary_observations import (  # noqa: E402
    load_marine_boundary_observations,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--observation-root", type=Path, required=True)
    parser.add_argument("--copy-mode", choices=("clone", "copy"), default="clone")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.source.is_file():
        raise FileNotFoundError(args.source)
    if not args.grid.is_file():
        raise FileNotFoundError(args.grid)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    destination = args.output_dir / args.source.name

    observations, inventory = load_marine_boundary_observations(args.observation_root)
    scaling = build_no3_scaling_climatology(observations, args.source, args.grid)
    support = nox_observation_support_by_boundary(observations, args.grid)

    if args.copy_mode == "clone":
        subprocess.run(["cp", "-c", str(args.source), str(destination)], check=True)
    else:
        shutil.copy2(args.source, destination)
    audit = update_no3_variables_in_place(destination, scaling, args.grid)

    inventory.to_csv(args.output_dir / "nutrient_source_inventory.csv", index=False)
    support.to_csv(args.output_dir / "no3_boundary_observation_support.csv", index=False)
    scaling.to_csv(args.output_dir / "no3_candidate_scaling_climatology.csv", index=False)
    audit.to_csv(args.output_dir / "no3_candidate_file_audit.csv", index=False)
    print(f"Created and verified NO3-only candidate: {destination}")


if __name__ == "__main__":
    main()
