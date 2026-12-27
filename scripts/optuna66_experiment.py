#!/usr/bin/env python3
"""Command-line entry point for the OPTUNA_66 controlled experiment."""

from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from roms_tuning.optuna66_experiment import main


if __name__ == "__main__":
    raise SystemExit(main())
