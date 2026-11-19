"""Resolve local data locations from one user-maintained configuration file."""

from __future__ import annotations

from dataclasses import dataclass, fields
import os
from pathlib import Path
from typing import Mapping

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility
    import tomli as tomllib


ENVIRONMENT_VARIABLES = {
    "optimization_root": "ROMS_OPT_DIR",
    "cost_root": "ROMS_COST_DIR",
    "skill_root": "ROMS_SKILL_DIR",
    "data_root": "ROMS_DATA_DIR",
    "marine_boundary_root": "ROMS_MARINE_BOUNDARY_DIR",
    "roms_docs_root": "ROMS_DOCS_DIR",
    "lhs_root": "ROMS_LHS_DIR",
    "python_environment": "ROMS_PYTHON_ENV",
}


def repository_root() -> Path:
    """Return the repository root independent of the current directory."""

    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProjectPaths:
    """Machine-specific paths shared by notebooks and command-line tools."""

    optimization_root: Path
    cost_root: Path
    skill_root: Path
    data_root: Path
    marine_boundary_root: Path
    roms_docs_root: Path
    lhs_root: Path
    python_environment: Path
    configuration_file: Path | None = None

    @property
    def config_root(self) -> Path:
        return repository_root() / "config"

    @property
    def docs_root(self) -> Path:
        return repository_root() / "docs"

    @property
    def notebooks_root(self) -> Path:
        return repository_root() / "notebooks"

    def as_dict(self) -> dict[str, Path]:
        return {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if item.name != "configuration_file"
        }


def _default_values() -> dict[str, Path]:
    desktop = Path.home() / "Desktop"
    return {
        "optimization_root": desktop / "Optimization",
        "cost_root": desktop / "COST_FILES",
        "skill_root": desktop / "SKILL",
        "data_root": desktop / "Data",
        "marine_boundary_root": desktop / "BaskindTS",
        "roms_docs_root": desktop / "ROMS-Core-Docs",
        "lhs_root": desktop / "LHS",
        "python_environment": Path.home() / "opt" / "anaconda3" / "envs" / "my_env",
    }


def _coerce_path(value: object, *, key: str) -> Path:
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        raise ValueError(f"Path setting {key!r} must be a nonempty path")
    return Path(value).expanduser()


def load_project_paths(
    config_file: Path | None = None,
    *,
    overrides: Mapping[str, str | os.PathLike[str]] | None = None,
    environ: Mapping[str, str] | None = None,
) -> ProjectPaths:
    """Load paths using defaults < local TOML < environment < overrides.

    The default private file is ``local_paths.toml`` in the repository root.
    Missing private configuration is allowed so a fresh clone remains usable
    with the documented Desktop defaults.
    """

    configured_file = Path(config_file) if config_file is not None else repository_root() / "local_paths.toml"
    values = _default_values()
    if configured_file.is_file():
        with configured_file.open("rb") as handle:
            payload = tomllib.load(handle)
        configured = payload.get("paths", {})
        unknown = sorted(set(configured).difference(ENVIRONMENT_VARIABLES))
        if unknown:
            raise ValueError(f"Unknown path settings in {configured_file}: {unknown}")
        for key, value in configured.items():
            values[key] = _coerce_path(value, key=key)

    active_environment = os.environ if environ is None else environ
    for key, variable in ENVIRONMENT_VARIABLES.items():
        value = active_environment.get(variable)
        if value:
            values[key] = _coerce_path(value, key=key)

    for key, value in (overrides or {}).items():
        if key not in ENVIRONMENT_VARIABLES:
            raise ValueError(f"Unknown explicit path override: {key!r}")
        values[key] = _coerce_path(value, key=key)

    return ProjectPaths(
        **values,
        configuration_file=configured_file if configured_file.is_file() else None,
    )
