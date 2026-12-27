#!/usr/bin/env python3
"""Isolated canonical audit and Optuna-study preparation for MO-BIO.

This module never reads or writes the legacy Optuna database.  The default
``audit`` command recalculates annual objectives directly from cost-summary
NetCDF files.  ``prepare-study`` creates/updates a separate study and imports
only completed runs with valid canonical objectives.  Re-running it later is
the intended way to add trials that are still running in the legacy study.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
import tomllib
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from . import candidate_parameter_utils as cpu
from .paths import load_project_paths, repository_root


ARCHIVED_NIT_OBJECTIVE_VERSION = "canonical_mo_bio_ward_obs_error_chrp_pooled_v2"
OBJECTIVE_VERSION = "canonical_mo_bio_no3_sqrt3_guarded_v1"
OBJECTIVE_COLUMNS = ("Canonical Cost", "Canonical Bottom pH Objective")
COMPARABLE_COST_COLUMN = "PLT-Comparable Cost"
CHRP_DIAGNOSTIC_COLUMN = "CHRP-Only Surface Nutrient Diagnostic"
HYPERVOLUME_REFERENCE_ATTR = "Hypervolume Reference Point"
HYPERVOLUME_VERSION_ATTR = "Hypervolume Reference Version"
ARCHIVED_V2_STUDY_NAME = "model_calibration_bio_canonical_v2"
ARCHIVED_NIT_STUDY_NAME = "model_calibration_bio_canonical_v2_nit"
DEFAULT_STUDY_NAME = "model_calibration_bio_canonical_cbn"
DEFAULT_DATABASE_NAME = "model_calibration_bio_canonical_cbn.db"
DEFAULT_RUN_NAME_PREFIX = "CBN_"
DEFAULT_ARTIFACT_NAMESPACE = "cbn"
ARCHIVED_GP_MAX_TRIAL_NUMBER = 133
DEFAULT_PROJECT_ROOT = repository_root()
DEFAULT_CONFIG_ROOT = DEFAULT_PROJECT_ROOT / "config"
DEFAULT_COMPONENTS_FILE = DEFAULT_CONFIG_ROOT / "canonical_mo_bio_components_no3.csv"
DEFAULT_PRIORS_FILE = DEFAULT_CONFIG_ROOT / "canonical_parameter_priors_cbn.csv"
DEFAULT_GUARDRAILS_FILE = DEFAULT_CONFIG_ROOT / "canonical_no3_guardrails.toml"
DEFAULT_OPENING_TRIALS_FILE = DEFAULT_CONFIG_ROOT / "canonical_cbn_opening_trials.toml"
_DEFAULT_PATHS = load_project_paths()
DEFAULT_OPTIMIZATION_ROOT = _DEFAULT_PATHS.optimization_root
DEFAULT_COST_ROOT = _DEFAULT_PATHS.cost_root
DEFAULT_OUTPUT_ROOT = DEFAULT_OPTIMIZATION_ROOT / "MO-BIO-CANONICAL"
CPP_OPTION_NAMES = ("CACO3", "RIVER_SEDIMENT", "USE_MOCSY")
CPP_CONDITIONAL_VARIABLES = {
    "CACO3": {
        "cacopf": ("cacopf",),
        "cacodr": ("cacodr",),
        "omega_thresh": ("omega_thresh",),
        "wsPCa": ("wsPCa",),
        "bUmaxCa": ("bUmaxCa_nspc0", "bUmaxCa_nspc1", "bUmaxCa_nspc2"),
    }
}
EXPECTED_PHYSICAL_TRACERS = ("temp", "salt")
EXPECTED_BIOLOGICAL_TRACERS = (
    "NO3", "NH4", "SiOH4", "smallphytoplankton", "diatom",
    "microzooplankton", "mesozooplankton", "detritus", "opal", "PO4",
    "chlorophyll1", "chlorophyll2", "oxygen", "TIC", "alkalinity",
)
CANONICAL_ADVECTION_PAIR = ("Upstream3", "Centered4")
GUARDRAIL_COMPONENTS = (
    "surface_ph",
    "bottom_ph",
    "surface_oxygen",
    "bottom_oxygen",
)
GUARDRAIL_CONSTRAINTS_ATTR = "Canonical Guardrail Constraints"
GUARDRAIL_FEASIBLE_ATTR = "Canonical Guardrails Feasible"
GUARDRAIL_VIOLATIONS_ATTR = "Canonical Guardrail Violations"
GUARDRAIL_NUMERICAL_EPSILON = 1.0e-12

OPTIMIZER_FAMILY_PREFIXES = (
    ("O66X_", "Chlorophyll bridge experiment"),
    ("C6CHL_", "Chlorophyll bridge experiment"),
    ("CBN_", "Canonical CBN TPE"),
    ("CB3N_", "Canonical nitrate-guarded TPE"),
    ("CB2E1_", "Canonical nitrogen TPE"),
    ("OPTUNA_BIO_CANONICAL_V2_", "Canonical v2 TPE"),
    ("OPTUNA_BIO_CANONICAL_", "Canonical TPE"),
    ("OPTUNA_BIO_MO_", "MO-BIO TPE"),
    ("GPR_", "GP"),
    ("OPTUNA_", "Legacy TPE"),
    ("LHS", "LHS"),
)


@dataclass(frozen=True)
class CanonicalStudyProfile:
    """One explicit canonical study identity and its safe operating policy."""

    key: str
    study_name: str
    database_name: str
    priors_filename: str
    components_filename: str
    objective_version: str
    run_name_prefix: str
    artifact_namespace: str
    isolate_objective_artifacts: bool
    writable: bool
    description: str

    def output_paths(self, root: Path) -> "CanonicalOutputPaths":
        return CanonicalOutputPaths(
            root,
            database_name=self.database_name,
            artifact_namespace=self.artifact_namespace,
            isolate_objective_artifacts=self.isolate_objective_artifacts,
            study_writable=self.writable,
        )

    def priors_file(self, config_root: Path = DEFAULT_CONFIG_ROOT) -> Path:
        return config_root / self.priors_filename

    def components_file(self, config_root: Path = DEFAULT_CONFIG_ROOT) -> Path:
        return config_root / self.components_filename


CANONICAL_STUDY_PROFILES = {
    "v2_archive": CanonicalStudyProfile(
        key="v2_archive",
        study_name=ARCHIVED_V2_STUDY_NAME,
        database_name="model_calibration_bio_canonical_v2.db",
        priors_filename="canonical_parameter_priors.csv",
        components_filename="canonical_mo_bio_components.csv",
        objective_version=ARCHIVED_NIT_OBJECTIVE_VERSION,
        run_name_prefix="OPTUNA_BIO_CANONICAL_V2_",
        artifact_namespace="v2_archive",
        isolate_objective_artifacts=False,
        writable=False,
        description="Completed canonical v2 study; diagnostics only.",
    ),
    "nit_archive": CanonicalStudyProfile(
        key="nit_archive",
        study_name=ARCHIVED_NIT_STUDY_NAME,
        database_name="model_calibration_bio_canonical_v2_nit.db",
        priors_filename="canonical_parameter_priors_nit.csv",
        components_filename="canonical_mo_bio_components.csv",
        objective_version=ARCHIVED_NIT_OBJECTIVE_VERSION,
        run_name_prefix="CB2E1_",
        artifact_namespace="v2_nit",
        isolate_objective_artifacts=False,
        writable=False,
        description="Completed nitrogen-expanded canonical v2 study; diagnostics only.",
    ),
    "v3_no3": CanonicalStudyProfile(
        key="v3_no3",
        study_name="model_calibration_bio_canonical_v3_no3",
        database_name="model_calibration_bio_canonical_v3_no3.db",
        priors_filename="canonical_parameter_priors_nit.csv",
        components_filename="canonical_mo_bio_components_no3.csv",
        objective_version=OBJECTIVE_VERSION,
        run_name_prefix="CB3N_",
        artifact_namespace="v3_no3",
        isolate_objective_artifacts=True,
        writable=False,
        description="Completed nitrate-prioritized canonical v3 study; diagnostics only.",
    ),
    "cbn": CanonicalStudyProfile(
        key="cbn",
        study_name=DEFAULT_STUDY_NAME,
        database_name=DEFAULT_DATABASE_NAME,
        priors_filename="canonical_parameter_priors_cbn.csv",
        components_filename="canonical_mo_bio_components_no3.csv",
        objective_version=OBJECTIVE_VERSION,
        run_name_prefix=DEFAULT_RUN_NAME_PREFIX,
        artifact_namespace=DEFAULT_ARTIFACT_NAMESPACE,
        isolate_objective_artifacts=True,
        writable=True,
        description="Active CBN study with nitrate-prioritized objectives and frozen pH/DO guardrails.",
    ),
}
ACTIVE_CANONICAL_PROFILE = "cbn"


def canonical_study_profile(key: str = ACTIVE_CANONICAL_PROFILE) -> CanonicalStudyProfile:
    """Return a maintained profile or fail with the available choices."""

    try:
        return CANONICAL_STUDY_PROFILES[key]
    except KeyError as error:
        raise ValueError(
            f"Unknown canonical study profile {key!r}; choose from "
            f"{sorted(CANONICAL_STUDY_PROFILES)}"
        ) from error


def optimizer_family(run_name: Any) -> str:
    """Classify run provenance using stable, most-specific prefixes."""

    text = str(run_name)
    for prefix, label in OPTIMIZER_FAMILY_PREFIXES:
        if text.startswith(prefix):
            return label
    return "Historical/manual"


def inherit_hypervolume_reference(source_study: Any, target_study: Any) -> list[float]:
    """Copy the frozen reporting reference without changing either objective."""

    source = source_study.user_attrs.get(HYPERVOLUME_REFERENCE_ATTR)
    if source is None:
        raise ValueError(
            f"Source study {source_study.study_name!r} has no frozen hypervolume reference"
        )
    reference = [float(value) for value in source]
    if len(reference) != 2 or not np.isfinite(reference).all():
        raise ValueError("The source hypervolume reference must contain two finite values")
    stored = target_study.user_attrs.get(HYPERVOLUME_REFERENCE_ATTR)
    if stored is None:
        target_study.set_user_attr(HYPERVOLUME_REFERENCE_ATTR, reference)
        version = source_study.user_attrs.get(HYPERVOLUME_VERSION_ATTR)
        if version is not None:
            target_study.set_user_attr(HYPERVOLUME_VERSION_ATTR, version)
    elif [float(value) for value in stored] != reference:
        raise ValueError("Source and target studies have different hypervolume references")
    return reference


def freeze_hypervolume_reference_from_history(
    study: Any,
    frame: pd.DataFrame,
    *,
    margin: float = 1.05,
) -> list[float]:
    """Freeze a reporting-only reference from feasible historical evidence."""

    stored = study.user_attrs.get(HYPERVOLUME_REFERENCE_ATTR)
    if stored is not None:
        return [float(value) for value in stored]
    if margin <= 1:
        raise ValueError("Hypervolume reference margin must be greater than one")
    usable = frame.loc[frame[GUARDRAIL_FEASIBLE_ATTR].eq(True), OBJECTIVE_COLUMNS]
    usable = usable.apply(pd.to_numeric, errors="coerce").dropna()
    if usable.empty:
        raise ValueError("No feasible historical objectives are available for hypervolume")
    reference = [float(usable[column].max() * margin) for column in OBJECTIVE_COLUMNS]
    study.set_user_attr(HYPERVOLUME_REFERENCE_ATTR, reference)
    study.set_user_attr(HYPERVOLUME_VERSION_ATTR, "canonical_no3_feasible_history_v1")
    study.set_user_attr("Hypervolume Reference Margin", float(margin))
    return reference


@dataclass(frozen=True)
class CanonicalOutputPaths:
    """All canonical artifacts live below one root, separate from MO-BIO."""

    root: Path
    database_name: str = DEFAULT_DATABASE_NAME
    artifact_namespace: str | None = DEFAULT_ARTIFACT_NAMESPACE
    isolate_objective_artifacts: bool = True
    study_writable: bool = True

    def _study_subdirectory(self, parent: str) -> Path:
        directory = self.root / parent
        return directory / self.artifact_namespace if self.artifact_namespace else directory

    @property
    def audit_directory(self) -> Path:
        directory = self.root / "audit"
        return (
            directory / self.artifact_namespace
            if self.isolate_objective_artifacts and self.artifact_namespace
            else directory
        )

    @property
    def cache_directory(self) -> Path:
        directory = self.root / "cache"
        return (
            directory / self.artifact_namespace
            if self.isolate_objective_artifacts and self.artifact_namespace
            else directory
        )

    @property
    def candidate_directory(self) -> Path:
        return self._study_subdirectory("candidates")

    @property
    def candidate_input_directory(self) -> Path:
        return self.candidate_directory / "input_files"

    @property
    def candidate_summary_file(self) -> Path:
        return self.candidate_directory / "canonical_candidate_summary.csv"

    def continuation_input_directory(self, target_year: int) -> Path:
        return self.candidate_directory / "continuations" / str(int(target_year)) / "input_files"

    def continuation_manifest_file(self, target_year: int) -> Path:
        return self.continuation_input_directory(target_year).parent / "continuation_manifest.csv"

    @property
    def figure_directory(self) -> Path:
        return self._study_subdirectory("figures")

    @property
    def optuna_directory(self) -> Path:
        return self.root / "optuna"

    @property
    def provenance_directory(self) -> Path:
        return self._study_subdirectory("provenance")

    @property
    def quality_directory(self) -> Path:
        directory = self.root / "quality_control"
        return (
            directory / self.artifact_namespace
            if self.isolate_objective_artifacts and self.artifact_namespace
            else directory
        )

    @property
    def run_map_directory(self) -> Path:
        return self.root / "run_maps"

    @property
    def component_metrics_file(self) -> Path:
        return self.audit_directory / "canonical_component_metrics.csv"

    @property
    def objective_file(self) -> Path:
        return self.audit_directory / "canonical_run_objectives.csv"

    @property
    def linked_year_components_file(self) -> Path:
        return self.audit_directory / "canonical_linked_year_pooled_components.csv"

    @property
    def linked_year_comparisons_file(self) -> Path:
        return self.audit_directory / "canonical_linked_year_comparisons.csv"

    @property
    def archive_file(self) -> Path:
        return self.cache_directory / "Model_Run_Summary_Bio_Canonical.csv"

    @property
    def failures_file(self) -> Path:
        return self.quality_directory / "canonical_audit_failures.csv"

    @property
    def quality_issues_file(self) -> Path:
        return self.quality_directory / "canonical_data_quality_issues.csv"

    @property
    def objective_exclusions_file(self) -> Path:
        return self.quality_directory / "canonical_objective_exclusions.csv"

    @property
    def observation_populations_file(self) -> Path:
        return self.audit_directory / "canonical_standard_observation_populations.csv"

    @property
    def correction_audit_file(self) -> Path:
        return self.quality_directory / "canonical_correction_audit.csv"

    @property
    def study_database(self) -> Path:
        return self.optuna_directory / self.database_name

    @property
    def historical_import_file(self) -> Path:
        return self.provenance_directory / "canonical_historical_import.csv"

    @property
    def numeric_support_file(self) -> Path:
        return self.provenance_directory / "canonical_historical_numeric_support.csv"

    @property
    def manifest_file(self) -> Path:
        return self.provenance_directory / "canonical_objective_manifest.json"

    @property
    def trial_provenance_file(self) -> Path:
        return self.provenance_directory / "canonical_trial_provenance.csv"


def ensure_output_layout(paths: CanonicalOutputPaths) -> None:
    for directory in (
        paths.audit_directory,
        paths.cache_directory,
        paths.candidate_directory,
        paths.candidate_input_directory,
        paths.figure_directory,
        paths.optuna_directory,
        paths.provenance_directory,
        paths.quality_directory,
        paths.run_map_directory,
    ):
        directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ComponentSpec:
    component: str
    label: str
    source: str
    model_variable: str
    observation_variable: str
    depth: str | None
    weight: float
    error_mode: str
    error_value: float
    include_in_total: bool
    bottom_ph_objective: bool
    required: bool
    pool_into: str | None


def _as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text not in {"true", "false"}:
        raise ValueError(f"Expected true/false, found {value!r}")
    return text == "true"


def load_component_specs(path: Path | str = DEFAULT_COMPONENTS_FILE) -> tuple[ComponentSpec, ...]:
    table = pd.read_csv(path, keep_default_na=False)
    required_columns = set(ComponentSpec.__dataclass_fields__)
    missing = sorted(required_columns - set(table.columns))
    if missing:
        raise ValueError(f"Component specification is missing columns: {missing}")
    if table["component"].duplicated().any():
        raise ValueError("Canonical component names must be unique")

    specs: list[ComponentSpec] = []
    for row in table.to_dict("records"):
        depth = str(row["depth"]).strip() or None
        if depth not in {None, "Surface", "Bottom"}:
            raise ValueError(f"Unknown depth {depth!r} for {row['component']}")
        error_mode = str(row["error_mode"]).strip()
        if error_mode not in {"absolute", "mean_fraction"}:
            raise ValueError(f"Unknown observational-error mode {error_mode!r}")
        spec = ComponentSpec(
            component=str(row["component"]).strip(),
            label=str(row["label"]).strip(),
            source=str(row["source"]).strip(),
            model_variable=str(row["model_variable"]).strip(),
            observation_variable=str(row["observation_variable"]).strip(),
            depth=depth,
            weight=float(row["weight"]),
            error_mode=error_mode,
            error_value=float(row["error_value"]),
            include_in_total=_as_bool(row["include_in_total"]),
            bottom_ph_objective=_as_bool(row["bottom_ph_objective"]),
            required=_as_bool(row["required"]),
            pool_into=str(row["pool_into"]).strip() or None,
        )
        if not np.isfinite(spec.weight) or spec.weight < 0:
            raise ValueError(f"Invalid weight for {spec.component}: {spec.weight}")
        if not np.isfinite(spec.error_value) or spec.error_value < 0:
            raise ValueError(
                f"Invalid observational error for {spec.component}: {spec.error_value}"
            )
        specs.append(spec)
    bottom = [spec for spec in specs if spec.bottom_ph_objective]
    if len(bottom) != 1 or not bottom[0].include_in_total:
        raise ValueError("Exactly one total-cost component must define bottom-pH objective two")
    if any(spec.required and not spec.include_in_total for spec in specs):
        raise ValueError("Diagnostic-only components cannot be required objective components")
    component_names = {spec.component for spec in specs}
    for spec in specs:
        if spec.pool_into is None:
            continue
        if spec.include_in_total or spec.required or spec.bottom_ph_objective:
            raise ValueError(
                f"Pooled source {spec.component!r} must be diagnostic-only"
            )
        if spec.pool_into not in component_names:
            raise ValueError(
                f"Pooled source {spec.component!r} has unknown target {spec.pool_into!r}"
            )
        target = next(item for item in specs if item.component == spec.pool_into)
        if not target.include_in_total:
            raise ValueError(
                f"Pooled target {spec.pool_into!r} must be a canonical component"
            )
    return tuple(specs)


def load_guardrails(
    path: Path | str = DEFAULT_GUARDRAILS_FILE,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Load the frozen component-NRMSE limits and their audit provenance."""

    source = Path(path)
    with source.open("rb") as handle:
        payload = tomllib.load(handle)
    configured = payload.get("limits", {})
    missing = sorted(set(GUARDRAIL_COMPONENTS).difference(configured))
    extra = sorted(set(configured).difference(GUARDRAIL_COMPONENTS))
    if missing or extra:
        raise ValueError(
            f"Guardrail components do not match the required set; "
            f"missing={missing}, extra={extra}"
        )
    limits: dict[str, float] = {}
    for component in GUARDRAIL_COMPONENTS:
        value = float(configured[component]["maximum_normalized_rmse"])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid guardrail for {component}: {value}")
        limits[component] = value
    metadata = {
        key: value for key, value in payload.items() if key != "limits"
    }
    metadata["limits"] = configured
    metadata["guardrails_file"] = str(source)
    metadata["guardrails_sha256"] = cpu.file_sha256(source)
    return limits, metadata


def add_guardrail_diagnostics(
    frame: pd.DataFrame,
    limits: Mapping[str, float],
) -> pd.DataFrame:
    """Attach four feasibility constraints derived from unweighted NRMSE.

    Component values in the canonical archive are normalized MSE, so their
    nonnegative square roots are the NRMSE values approved for the guardrails.
    The small subtraction is numerical tolerance only; it is not a scientific
    performance allowance.
    """

    result = frame.copy()
    constraint_columns: list[str] = []
    nrmse_columns: list[str] = []
    for component in GUARDRAIL_COMPONENTS:
        source_column = f"Canonical Component: {component}"
        if source_column not in result:
            result[source_column] = np.nan
        mse = pd.to_numeric(result[source_column], errors="coerce")
        nrmse_column = f"Guardrail NRMSE: {component}"
        constraint_column = f"Guardrail Constraint: {component}"
        result[nrmse_column] = np.sqrt(mse.where(mse.ge(0)))
        result[constraint_column] = (
            result[nrmse_column] / float(limits[component])
            - 1.0
            - GUARDRAIL_NUMERICAL_EPSILON
        )
        nrmse_columns.append(nrmse_column)
        constraint_columns.append(constraint_column)

    finite = np.isfinite(result[constraint_columns]).all(axis=1)
    feasible = finite & result[constraint_columns].le(0).all(axis=1)
    result[GUARDRAIL_FEASIBLE_ATTR] = feasible
    result[GUARDRAIL_CONSTRAINTS_ATTR] = result[constraint_columns].apply(
        lambda row: [
            float(value) if np.isfinite(value) else float("inf")
            for value in row
        ],
        axis=1,
    )

    def violations(row: pd.Series) -> str:
        names = [
            component
            for component, column in zip(GUARDRAIL_COMPONENTS, constraint_columns)
            if not np.isfinite(row[column]) or float(row[column]) > 0
        ]
        return "|".join(names)

    result[GUARDRAIL_VIOLATIONS_ATTR] = result.apply(violations, axis=1)
    return result


def canonical_guardrail_constraints(trial: Any) -> tuple[float, ...]:
    """Return frozen pH/DO constraints for Optuna's constrained TPE."""

    values = trial.user_attrs.get(GUARDRAIL_CONSTRAINTS_ATTR)
    if values is None or len(values) != len(GUARDRAIL_COMPONENTS):
        return tuple(float("inf") for _ in GUARDRAIL_COMPONENTS)
    return tuple(float(value) for value in values)


def observational_error(spec: ComponentSpec, observation_mean: float) -> float:
    """Return the configured observational-error scale in dimensional units."""

    if spec.error_mode == "absolute":
        return spec.error_value
    return abs(observation_mean) * spec.error_value


def observation_population_fingerprint(observation: np.ndarray) -> str:
    """Return a stable signature of an observation array and its finite mask."""

    values = np.ma.asarray(observation, dtype=float).filled(np.nan)
    finite = np.isfinite(values)
    digest = sha256()
    digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
    digest.update(np.asarray(finite, dtype=np.uint8).tobytes())
    digest.update(np.asarray(values[finite], dtype="<f8").tobytes())
    return digest.hexdigest()


def _year_from_inventory_row(row: Mapping[str, Any]) -> int:
    """Infer a year only when a readable station file cannot provide one."""

    for column in ("Run Name", "Cost File", "Station File"):
        matches = re.findall(r"(?<!\d)(20\d{2})(?!\d)", str(row.get(column, "")))
        if matches:
            return int(matches[-1])
    # Project convention: an unlabelled run is a 2005 run.
    return 2005


def resolve_inventory_model_years(
    inventory: pd.DataFrame,
    *,
    cost_root: Path | str,
) -> pd.DataFrame:
    """Attach the modeled year, preferring station time over run-name inference."""

    from netCDF4 import Dataset

    root = Path(cost_root)
    resolved = cpu.normalize_run_inventory_names(inventory.copy())
    years: list[int] = []
    sources: list[str] = []
    for row in resolved.to_dict("records"):
        year: int | None = None
        station_name = row.get("Station File")
        if pd.notna(station_name):
            station_path = root / str(station_name)
            if station_path.is_file():
                try:
                    with Dataset(station_path, mode="r") as dataset:
                        value = pd.to_numeric(
                            pd.Series([cpu.get_model_year(dataset)]), errors="coerce"
                        ).iloc[0]
                    if np.isfinite(value):
                        year = int(value)
                except (OSError, ValueError, KeyError, IndexError):
                    year = None
        if year is None:
            year = _year_from_inventory_row(row)
            sources.append("run-name convention")
        else:
            sources.append("station file")
        years.append(year)
    resolved["_Resolved Model Year"] = years
    resolved["_Model Year Source"] = sources
    return resolved


def build_observation_population_standards(
    inventory: pd.DataFrame,
    *,
    cost_root: Path | str,
    specs: Sequence[ComponentSpec],
) -> pd.DataFrame:
    """Select the modal observation population for each year and source.

    Every run in a model year is expected to use the same observation values
    and finite-data mask.  The most frequently occurring fingerprint is the
    standard; ties prefer the population with more observations.  The output
    records support so a user can audit exactly how the standard was chosen.
    """

    from netCDF4 import Dataset

    root = Path(cost_root)
    resolved = (
        inventory
        if "_Resolved Model Year" in inventory.columns
        else resolve_inventory_model_years(inventory, cost_root=root)
    )
    candidates: list[dict[str, Any]] = []
    for row in resolved.dropna(subset=["Run Name", "Cost File"]).to_dict("records"):
        path = root / str(row["Cost File"])
        if not path.is_file():
            continue
        try:
            with Dataset(path, mode="r") as dataset:
                for spec in specs:
                    try:
                        observation = _variable_array(
                            dataset, spec.observation_variable, spec.depth
                        )
                    except (KeyError, ValueError, IndexError):
                        continue
                    finite_count = int(np.isfinite(observation).sum())
                    candidates.append(
                        {
                            "Model Year": int(row["_Resolved Model Year"]),
                            "component": spec.component,
                            "label": spec.label,
                            "source": spec.source,
                            "pool_into": spec.pool_into,
                            "observation_count": finite_count,
                            "observation_fingerprint": observation_population_fingerprint(
                                observation
                            ),
                            "Run Name": str(row["Run Name"]),
                        }
                    )
        except OSError:
            continue
    candidate_table = pd.DataFrame(candidates)
    if candidate_table.empty:
        return pd.DataFrame()

    standards: list[dict[str, Any]] = []
    for (year, component), group in candidate_table.groupby(
        ["Model Year", "component"], sort=True
    ):
        choices = (
            group.groupby(
                ["observation_fingerprint", "observation_count"], as_index=False
            )
            .agg(Supporting_Runs=("Run Name", "nunique"))
            .sort_values(
                ["Supporting_Runs", "observation_count", "observation_fingerprint"],
                ascending=[False, False, True],
            )
        )
        selected = choices.iloc[0]
        matching = group.loc[
            group["observation_fingerprint"].eq(
                selected["observation_fingerprint"]
            )
            & group["observation_count"].eq(selected["observation_count"])
        ]
        first = group.iloc[0]
        standards.append(
            {
                "Model Year": int(year),
                "component": component,
                "label": first["label"],
                "source": first["source"],
                "pool_into": first["pool_into"],
                "Expected Observation Count": int(selected["observation_count"]),
                "Observation Fingerprint": selected["observation_fingerprint"],
                "Supporting Runs": int(selected["Supporting_Runs"]),
                "Runs Scanned": int(group["Run Name"].nunique()),
                "Support Fraction": float(
                    selected["Supporting_Runs"] / group["Run Name"].nunique()
                ),
                "Representative Run": sorted(matching["Run Name"].astype(str))[0],
                "Selection Policy": "modal fingerprint; larger count breaks ties",
            }
        )
    return pd.DataFrame(standards)


def lock_existing_observation_standards(
    discovered: pd.DataFrame,
    existing_file: Path | str,
) -> pd.DataFrame:
    """Preserve accepted standards for known years and add only new keys.

    A study may gain a genuinely new model year, but an existing year's
    observation fingerprint must not drift merely because archive membership
    changes.  Adopting a different population for an established year is a
    scientific objective change and requires a new objective version/study.
    """

    if discovered.empty:
        return discovered
    path = Path(existing_file)
    keys = ["Model Year", "component"]
    current = discovered.copy()
    current["Current Modal Observation Count"] = current[
        "Expected Observation Count"
    ]
    current["Current Modal Fingerprint"] = current["Observation Fingerprint"]
    if not path.is_file():
        current["Standard Origin"] = "newly discovered"
        current["Standard Matches Current Modal"] = True
        return current

    existing = pd.read_csv(path)
    required = {*keys, "Expected Observation Count", "Observation Fingerprint"}
    missing = sorted(required - set(existing.columns))
    if missing:
        raise ValueError(
            f"Existing observation-standard file is missing columns: {missing}"
        )
    if existing.duplicated(keys).any():
        raise ValueError("Existing observation standards contain duplicate year/components")
    accepted = existing[
        [*keys, "Expected Observation Count", "Observation Fingerprint"]
    ].rename(
        columns={
            "Expected Observation Count": "Locked Observation Count",
            "Observation Fingerprint": "Locked Observation Fingerprint",
        }
    )
    current = current.merge(accepted, on=keys, how="left", validate="one_to_one")
    known = current["Locked Observation Fingerprint"].notna()
    current.loc[known, "Expected Observation Count"] = current.loc[
        known, "Locked Observation Count"
    ].astype(int)
    current.loc[known, "Observation Fingerprint"] = current.loc[
        known, "Locked Observation Fingerprint"
    ]
    current["Standard Origin"] = np.where(
        known, "locked from prior v2 audit", "newly discovered"
    )
    current["Standard Matches Current Modal"] = (
        current["Expected Observation Count"].astype(int)
        == current["Current Modal Observation Count"].astype(int)
    ) & current["Observation Fingerprint"].eq(
        current["Current Modal Fingerprint"]
    )
    return current.drop(
        columns=["Locked Observation Count", "Locked Observation Fingerprint"]
    )


def _population_lookup(
    standards: pd.DataFrame | None,
) -> dict[tuple[int, str], Mapping[str, Any]]:
    if standards is None or standards.empty:
        return {}
    return {
        (int(row["Model Year"]), str(row["component"])): row
        for row in standards.to_dict("records")
    }


def _apply_population_standard(
    result: dict[str, Any],
    observation: np.ndarray,
    standard: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Annotate a source result and invalidate nonstandard populations."""

    actual_fingerprint = observation_population_fingerprint(observation)
    result["observation_fingerprint"] = actual_fingerprint
    if standard is None:
        result["expected_observation_count"] = np.nan
        result["expected_observation_fingerprint"] = None
        result["observation_population_match"] = True
        return result
    expected_count = int(standard["Expected Observation Count"])
    expected_fingerprint = str(standard["Observation Fingerprint"])
    matches = (
        int(result["observation_count"]) == expected_count
        and actual_fingerprint == expected_fingerprint
    )
    result["expected_observation_count"] = expected_count
    result["expected_observation_fingerprint"] = expected_fingerprint
    result["observation_population_match"] = matches
    if not matches:
        result["status"] = "nonstandard_observation_population"
        result["weighted_contribution"] = np.nan
    return result


def parse_tracer_advection(text: Any) -> dict[str, tuple[str, str]]:
    """Parse ROMS NLM_TADV text into tracer-specific horizontal/vertical pairs."""

    pairs: dict[str, tuple[str, str]] = {}
    for line in str(text or "").splitlines():
        match = re.match(r"^\s*([^:\s]+):\s+(\S+)\s+(\S+)\s*$", line)
        if match and match.group(1).upper() != "ADVECTION":
            pairs[match.group(1)] = (match.group(2), match.group(3))
    return pairs


def advection_metadata(dataset: Any) -> dict[str, Any]:
    """Return actual tracer schemes and canonical-policy compliance flags."""

    pairs = parse_tracer_advection(getattr(dataset, "NLM_TADV", ""))
    result: dict[str, Any] = {
        f"Advection {tracer}": "_".join(pairs[tracer]) if tracer in pairs else np.nan
        for tracer in (*EXPECTED_PHYSICAL_TRACERS, *EXPECTED_BIOLOGICAL_TRACERS)
    }
    physical_complete = all(tracer in pairs for tracer in EXPECTED_PHYSICAL_TRACERS)
    biological_complete = all(tracer in pairs for tracer in EXPECTED_BIOLOGICAL_TRACERS)
    physical_ok = physical_complete and all(
        pairs[tracer] == CANONICAL_ADVECTION_PAIR for tracer in EXPECTED_PHYSICAL_TRACERS
    )
    biological_ok = biological_complete and all(
        pairs[tracer] == CANONICAL_ADVECTION_PAIR for tracer in EXPECTED_BIOLOGICAL_TRACERS
    )
    result.update(
        {
            "Physical Advection Metadata Complete": physical_complete,
            "Biological Advection Metadata Complete": biological_complete,
            "Physical Advection Policy Compliant": physical_ok,
            "Biological Advection Policy Compliant": biological_ok,
            "All Tracer Advection Policy Compliant": physical_ok and biological_ok,
            "Advection Configuration": json.dumps(pairs, sort_keys=True),
        }
    )
    return result


def cpp_metadata(dataset: Any) -> dict[str, Any]:
    """Extract CPP states and conditional CACO3 values without xarray."""

    states = cpu.get_cpp_option_states(dataset, CPP_OPTION_NAMES)
    result: dict[str, Any] = dict(states)
    for parent, variables in CPP_CONDITIONAL_VARIABLES.items():
        for variable_name, output_names in variables.items():
            if not states[parent]:
                result.update({name: np.nan for name in output_names})
                continue
            if variable_name not in dataset.variables:
                raise ValueError(f"{parent} is enabled but {variable_name} is missing")
            values = np.ma.asarray(dataset.variables[variable_name][...], dtype=float).filled(np.nan).reshape(-1)
            if len(values) != len(output_names) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {parent} values for {variable_name}")
            result.update({name: float(value) for name, value in zip(output_names, values)})
    result["CPP Policy Valid"] = not bool(states["USE_MOCSY"]) or bool(states["CACO3"])
    return result


def calculate_component(
    model: np.ndarray,
    observation: np.ndarray,
    spec: ComponentSpec,
) -> dict[str, Any]:
    """Calculate one Ward normalized-MSE component using ddof=0.

    Every finite observation must have a finite model value.  This prevents a
    model from improving an objective merely by dropping difficult observed
    points.  Non-finite observations are outside the comparison population.
    """

    model_values = np.ma.asarray(model, dtype=float).filled(np.nan)
    observation_values = np.ma.asarray(observation, dtype=float).filled(np.nan)
    base: dict[str, Any] = {
        "status": "calculated",
        "observation_count": 0,
        "paired_count": 0,
        "model_coverage": np.nan,
        "observation_mean": np.nan,
        "observation_std_ddof0": np.nan,
        "observational_error": np.nan,
        "normalization_variance": np.nan,
        "bias": np.nan,
        "rmse": np.nan,
        "normalized_rmse": np.nan,
        "normalized_mse": np.nan,
        "weight": spec.weight,
        "squared_weight": spec.weight**2,
        "weighted_contribution": np.nan,
    }
    if model_values.shape != observation_values.shape:
        base["status"] = "shape_mismatch"
        return base

    observed = np.isfinite(observation_values)
    observation_count = int(observed.sum())
    paired = observed & np.isfinite(model_values)
    paired_count = int(paired.sum())
    coverage = paired_count / observation_count if observation_count else np.nan
    base.update(
        observation_count=observation_count,
        paired_count=paired_count,
        model_coverage=coverage,
    )
    if observation_count == 0:
        base["status"] = "no_finite_observations"
        return base
    if paired_count != observation_count:
        base["status"] = "incomplete_model_coverage"
        return base

    paired_model = model_values[paired]
    paired_observation = observation_values[paired]
    mean_observation = float(np.mean(paired_observation))
    std_observation = float(np.std(paired_observation, ddof=0))
    error = float(observational_error(spec, mean_observation))
    denominator = std_observation**2 + error**2
    residual = paired_model - paired_observation
    bias = float(np.mean(residual))
    mse = float(np.mean(residual**2))
    rmse = float(np.sqrt(mse))
    base.update(
        observation_mean=mean_observation,
        observation_std_ddof0=std_observation,
        observational_error=error,
        normalization_variance=denominator,
        bias=bias,
        rmse=rmse,
    )
    if not np.isfinite(denominator) or denominator <= 0:
        base["status"] = "nonpositive_normalization_variance"
        return base

    normalized_mse = mse / denominator
    base.update(
        normalized_rmse=float(np.sqrt(normalized_mse)),
        normalized_mse=float(normalized_mse),
        weighted_contribution=float(normalized_mse * spec.weight**2),
    )
    return base


def _variable_array(dataset: Any, variable_name: str, depth: str | None) -> np.ndarray:
    if variable_name not in dataset.variables:
        raise KeyError(variable_name)
    variable = dataset.variables[variable_name]
    values = np.ma.asarray(variable[...], dtype=float).filled(np.nan)
    if depth is None:
        return values
    if "Depth" not in variable.dimensions:
        raise ValueError(f"{variable_name} has no Depth dimension")
    depth_axis = variable.dimensions.index("Depth")
    depth_index = 0 if depth == "Surface" else 1
    if values.shape[depth_axis] <= depth_index:
        raise ValueError(f"{variable_name} has no {depth} level")
    return np.take(values, depth_index, axis=depth_axis)


def evaluate_cost_file(
    cost_file: Path | str,
    specs: Sequence[ComponentSpec],
    *,
    run_name: str,
    model_year: int | None = None,
    population_standards: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate one annual file using fixed components and pooled CHRP pairs.

    The twelve canonical components define ``M``.  CHRP surface nutrient pairs
    are pooled into their matching PLT components when the standard population
    for that year contains CHRP observations.  The PLT-only calculation is
    retained as a cross-year continuation diagnostic and is never substituted
    for the Optuna objective.
    """

    from netCDF4 import Dataset

    standards = _population_lookup(population_standards)
    arrays: dict[str, dict[str, np.ndarray]] = {}
    source_results: dict[str, dict[str, Any]] = {}
    with Dataset(Path(cost_file), mode="r") as dataset:
        for spec in specs:
            try:
                model = _variable_array(dataset, spec.model_variable, spec.depth)
                observation = _variable_array(
                    dataset, spec.observation_variable, spec.depth
                )
                result = calculate_component(model, observation, spec)
            except (KeyError, ValueError, IndexError) as error:
                model = np.array([])
                observation = np.array([])
                result = calculate_component(np.array([]), np.array([]), spec)
                result["status"] = f"unavailable: {error}"
            standard = (
                standards.get((int(model_year), spec.component))
                if model_year is not None
                else None
            )
            unavailable_status = result["status"] if result["status"].startswith("unavailable:") else None
            result = _apply_population_standard(result, observation, standard)
            if unavailable_status is not None:
                result["status"] = unavailable_status
                result["weighted_contribution"] = np.nan
            arrays[spec.component] = {
                "model": np.asarray(model, dtype=float).ravel(),
                "observation": np.asarray(observation, dtype=float).ravel(),
            }
            source_results[spec.component] = result

    pooled_by_target: dict[str, list[ComponentSpec]] = {}
    for spec in specs:
        if spec.pool_into is not None:
            pooled_by_target.setdefault(spec.pool_into, []).append(spec)

    def expected_or_observed(result: Mapping[str, Any]) -> int:
        expected = pd.to_numeric(
            pd.Series([result.get("expected_observation_count")]), errors="coerce"
        ).iloc[0]
        return (
            int(expected)
            if np.isfinite(expected)
            else int(result["observation_count"])
        )

    records: list[dict[str, Any]] = []
    primary_results: dict[str, dict[str, Any]] = {}
    canonical_results: dict[str, dict[str, Any]] = {}
    for spec in specs:
        source_result = source_results[spec.component]
        if not spec.include_in_total:
            records.append(
                {"Run Name": run_name, "Model Year": model_year, **asdict(spec), **source_result}
            )
            continue

        primary_results[spec.component] = source_result
        supplemental_specs = pooled_by_target.get(spec.component, [])
        active_supplemental = []
        for supplemental in supplemental_specs:
            supplemental_result = source_results[supplemental.component]
            expected = supplemental_result.get("expected_observation_count")
            expected_active = pd.notna(expected) and int(expected) > 0
            observed_active = int(supplemental_result["observation_count"]) > 0
            if expected_active or (not standards and observed_active):
                active_supplemental.append(supplemental)

        active_sources = [spec, *active_supplemental]
        invalid_sources = [
            source_spec
            for source_spec in active_sources
            if source_results[source_spec.component]["status"] != "calculated"
        ]
        if invalid_sources:
            result = dict(source_result)
            if not (
                len(invalid_sources) == 1
                and invalid_sources[0].component == spec.component
            ):
                result["status"] = "invalid_source: " + "; ".join(
                    f"{item.component}={source_results[item.component]['status']}"
                    for item in invalid_sources
                )
            result["weighted_contribution"] = np.nan
            result["normalized_mse"] = np.nan
            result["normalized_rmse"] = np.nan
        else:
            pooled_model = np.concatenate(
                [arrays[item.component]["model"] for item in active_sources]
            )
            pooled_observation = np.concatenate(
                [arrays[item.component]["observation"] for item in active_sources]
            )
            result = calculate_component(pooled_model, pooled_observation, spec)
            result["expected_observation_count"] = int(
                sum(
                    expected_or_observed(source_results[item.component])
                    for item in active_sources
                )
            )
            result["expected_observation_fingerprint"] = "pooled source standards"
            result["observation_population_match"] = True
            result["observation_fingerprint"] = observation_population_fingerprint(
                pooled_observation
            )
        result["primary_source"] = spec.source
        result["primary_observation_count"] = source_result["observation_count"]
        result["primary_normalized_mse"] = source_result["normalized_mse"]
        result["supplemental_sources"] = "|".join(
            item.source for item in active_supplemental
        )
        result["supplemental_observation_count"] = int(
            sum(
                source_results[item.component]["observation_count"]
                for item in active_supplemental
            )
        )
        result["pooled_source_components"] = "|".join(
            item.component for item in active_sources
        )
        canonical_results[spec.component] = result
        records.append(
            {"Run Name": run_name, "Model Year": model_year, **asdict(spec), **result}
        )

    components = pd.DataFrame(records)
    included = components.loc[components["include_in_total"]]
    component_count = int(len(included))
    required_valid = included["status"].eq("calculated").all()
    weighted_sum = (
        float(included["weighted_contribution"].sum())
        if required_valid and included["weighted_contribution"].notna().all()
        else np.nan
    )
    total = weighted_sum / component_count if np.isfinite(weighted_sum) and component_count else np.nan
    weight_sum = float(included["squared_weight"].sum())

    primary_valid = all(
        result["status"] == "calculated" for result in primary_results.values()
    )
    primary_weighted_sum = (
        float(sum(result["weighted_contribution"] for result in primary_results.values()))
        if primary_valid
        else np.nan
    )
    comparable_cost = (
        primary_weighted_sum / component_count
        if np.isfinite(primary_weighted_sum) and component_count
        else np.nan
    )

    active_chrp = [
        source_results[spec.component]
        for spec in specs
        if spec.source == "CHRP"
        and expected_or_observed(source_results[spec.component]) > 0
    ]
    chrp_diagnostic = (
        float(np.mean([result["normalized_mse"] for result in active_chrp]))
        if active_chrp
        and all(result["status"] == "calculated" for result in active_chrp)
        else np.nan
    )
    bottom = components.loc[components["bottom_ph_objective"]]
    bottom_objective = (
        float(bottom.iloc[0]["normalized_rmse"])
        if len(bottom) == 1 and bottom.iloc[0]["status"] == "calculated"
        else np.nan
    )
    summary = {
        "Run Name": run_name,
        "Cost File": str(cost_file),
        "Model Year": model_year,
        OBJECTIVE_COLUMNS[0]: total,
        OBJECTIVE_COLUMNS[1]: bottom_objective,
        COMPARABLE_COST_COLUMN: comparable_cost,
        CHRP_DIAGNOSTIC_COLUMN: chrp_diagnostic,
        "Canonical Weighted Sum": weighted_sum,
        "Canonical Weighted Mean Diagnostic": weighted_sum / weight_sum
        if np.isfinite(weighted_sum) and weight_sum > 0
        else np.nan,
        "Required Components": component_count,
        "Valid Required Components": int(included["status"].eq("calculated").sum()),
        "Objective Status": "valid" if np.isfinite(total) and np.isfinite(bottom_objective) else "invalid",
        "Objective Version": OBJECTIVE_VERSION,
    }
    return components, summary


def audit_inventory(
    inventory: pd.DataFrame,
    *,
    cost_root: Path | str,
    specs: Sequence[ComponentSpec],
    population_standards: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Audit every inventory row with a completed, readable cost file."""

    required = {"Run Name", "Cost File"}
    missing = sorted(required - set(inventory.columns))
    if missing:
        raise ValueError(f"Run inventory is missing columns: {missing}")
    root = Path(cost_root)
    component_tables: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    normalized = (
        resolve_inventory_model_years(inventory, cost_root=root)
        if "Station File" in inventory.columns
        else inventory.assign(
            **{"_Resolved Model Year": inventory.apply(_year_from_inventory_row, axis=1)}
        )
    )
    standards = (
        population_standards
        if population_standards is not None
        else build_observation_population_standards(
            normalized, cost_root=root, specs=specs
        )
    )
    for _, row in normalized.dropna(subset=["Run Name", "Cost File"]).iterrows():
        run_name = str(row["Run Name"])
        filename = str(row["Cost File"])
        path = root / filename
        if not path.is_file():
            failures.append(
                {"Run Name": run_name, "Cost File": filename, "Status": "not complete", "Error": "file not found"}
            )
            continue
        try:
            components, summary = evaluate_cost_file(
                path,
                specs,
                run_name=run_name,
                model_year=int(row["_Resolved Model Year"]),
                population_standards=standards,
            )
            component_tables.append(components)
            summaries.append(summary)
        except Exception as error:
            failures.append(
                {"Run Name": run_name, "Cost File": filename, "Status": "unreadable", "Error": str(error)}
            )
    component_table = (
        pd.concat(component_tables, ignore_index=True)
        if component_tables
        else pd.DataFrame()
    )
    return component_table, pd.DataFrame(summaries), pd.DataFrame(failures)


def refresh_canonical_archive(
    inventory: pd.DataFrame,
    *,
    cost_root: Path | str,
    parameter_names: Sequence[str],
    specs: Sequence[ComponentSpec],
    population_standards: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build a self-contained canonical archive directly from source NetCDF files."""

    from netCDF4 import Dataset

    required = {"Run Name", "Cost File", "Station File"}
    missing = sorted(required - set(inventory.columns))
    if missing:
        raise ValueError(f"Run inventory is missing columns: {missing}")
    root = Path(cost_root)
    normalized = (
        inventory.copy()
        if "_Resolved Model Year" in inventory.columns
        else resolve_inventory_model_years(inventory, cost_root=root)
    )
    records: list[dict[str, Any]] = []
    component_tables: list[pd.DataFrame] = []
    failures: list[dict[str, Any]] = []
    conditional_input_names = {
        variable_name
        for definitions in CPP_CONDITIONAL_VARIABLES.values()
        for variable_name in definitions
    }
    for _, row in normalized.dropna(subset=["Run Name", "Cost File", "Station File"]).iterrows():
        run_name = str(row["Run Name"])
        cost_name = str(row["Cost File"])
        station_name = str(row["Station File"])
        result: dict[str, Any] = {
            "Run Name": run_name,
            "Cost File": cost_name,
            "Station File": station_name,
            "Objective Version": OBJECTIVE_VERSION,
            "dstart_year": int(row["_Resolved Model Year"]),
            "Model Year Source": row.get("_Model Year Source", "unknown"),
        }
        cost_path = root / cost_name
        if cost_path.is_file():
            try:
                components, summary = evaluate_cost_file(
                    cost_path,
                    specs,
                    run_name=run_name,
                    model_year=int(row["_Resolved Model Year"]),
                    population_standards=population_standards,
                )
                component_tables.append(components)
                result.update({key: value for key, value in summary.items() if key not in {"Run Name", "Cost File"}})
                for component in components.itertuples(index=False):
                    result[f"Canonical Component: {component.component}"] = component.normalized_mse
                result["Cost Status"] = "Success"
            except Exception as error:
                result["Cost Status"] = f"ERROR: {error}"
                result.setdefault(OBJECTIVE_COLUMNS[0], np.nan)
                result.setdefault(OBJECTIVE_COLUMNS[1], np.nan)
                result["Objective Status"] = "invalid"
                failures.append({"Run Name": run_name, "File Type": "Cost", "File": str(cost_path), "Error": str(error)})
        else:
            result["Cost Status"] = "ERROR: file not found"
            result[OBJECTIVE_COLUMNS[0]] = np.nan
            result[OBJECTIVE_COLUMNS[1]] = np.nan
            result["Objective Status"] = "incomplete"
            failures.append({"Run Name": run_name, "File Type": "Cost", "File": str(cost_path), "Error": "file not found"})

        station_path = root / station_name
        if station_path.is_file():
            try:
                with Dataset(station_path, mode="r") as dataset:
                    result.update(cpp_metadata(dataset))
                    for parameter in parameter_names:
                        if parameter in conditional_input_names:
                            continue
                        result.update(cpu.get_parameter_values(dataset, parameter))
                    result["dstart_year"] = cpu.get_model_year(dataset)
                    run_date, fallback, history = cpu.get_run_date_from_history(dataset)
                    result["Station Run Date"] = run_date
                    result["Station Date Is Fallback"] = fallback
                    result["Station History"] = history
                    nl_tnu2 = cpu.get_parameter_values(dataset, "nl_tnu2")
                    result["nl_tnu2_tracer9"] = nl_tnu2.get("nl_tnu2_tracer9", np.nan)
                    result.update(advection_metadata(dataset))
                result["Parameter Status"] = "Success"
            except Exception as error:
                result["Parameter Status"] = f"ERROR: {error}"
                failures.append({"Run Name": run_name, "File Type": "Station", "File": str(station_path), "Error": str(error)})
        else:
            result["Parameter Status"] = "ERROR: file not found"
            failures.append({"Run Name": run_name, "File Type": "Station", "File": str(station_path), "Error": "file not found"})
        records.append(result)
    archive = pd.DataFrame(records).dropna(axis=1, how="all")
    components = pd.concat(component_tables, ignore_index=True) if component_tables else pd.DataFrame()
    return archive, components, pd.DataFrame(failures, columns=["Run Name", "File Type", "File", "Error"])


def canonical_objective_exclusions(
    archive: pd.DataFrame,
    components: pd.DataFrame,
) -> pd.DataFrame:
    """Return one actionable row per source that excluded a run from v2."""

    columns = [
        "Run Name",
        "Model Year",
        "Cost File",
        "component",
        "label",
        "source",
        "pool_into",
        "status",
        "observation_count",
        "expected_observation_count",
        "paired_count",
        "model_coverage",
        "observation_population_match",
        "Recommended Action",
    ]
    excluded = pd.DataFrame(columns=columns)
    if not components.empty:
        table = components.copy()
        expected = pd.to_numeric(
            table.get("expected_observation_count"), errors="coerce"
        )
        relevant_source = table["include_in_total"].astype(bool) | (
            table["pool_into"].notna() & expected.gt(0)
        )
        excluded = table.loc[
            relevant_source & table["status"].ne("calculated")
        ].copy()
        if not excluded.empty:
            cost_files = archive[["Run Name", "Cost File"]].drop_duplicates(
                "Run Name"
            )
            excluded = excluded.merge(cost_files, on="Run Name", how="left")
            excluded["Recommended Action"] = np.where(
                excluded["status"].str.contains(
                    "nonstandard_observation_population", na=False
                ),
                "Regenerate the cost file with the standard observation population for this year.",
                np.where(
                    excluded["status"].str.contains(
                        "incomplete_model_coverage", na=False
                    ),
                    "Inspect the station/cost file for missing model values, then regenerate the cost file.",
                    "Inspect the source variables and regenerate the cost file before re-importing this run.",
                ),
            )
            excluded = excluded.reindex(columns=columns)

    already_reported = set(excluded["Run Name"].dropna().astype(str))
    nonvalid = archive.loc[
        archive["Objective Status"].ne("valid")
        & ~archive["Run Name"].astype(str).isin(already_reported)
    ]
    whole_run_rows = []
    for _, row in nonvalid.iterrows():
        year = pd.to_numeric(
            pd.Series([row.get("dstart_year")]), errors="coerce"
        ).iloc[0]
        objective_status = str(row.get("Objective Status", "unavailable"))
        cost_status = str(row.get("Cost Status", "unavailable"))
        whole_run_rows.append(
            {
                "Run Name": row["Run Name"],
                "Model Year": int(year) if np.isfinite(year) else np.nan,
                "Cost File": row.get("Cost File"),
                "component": "<whole run>",
                "label": "Whole-run objective",
                "source": "Cost file",
                "pool_into": None,
                "status": f"{objective_status}: {cost_status}",
                "Recommended Action": (
                    "Restore or regenerate a readable cost file, refresh the audit, "
                    "and confirm that the run then passes component checks."
                ),
            }
        )
    if whole_run_rows:
        excluded = pd.concat(
            [excluded, pd.DataFrame(whole_run_rows).reindex(columns=columns)],
            ignore_index=True,
        )
    return excluded.reindex(columns=columns).sort_values(
        ["Model Year", "Run Name", "component"]
    )


def load_or_refresh_canonical_cache(
    *,
    mode: str,
    inventory_file: Path,
    inventory_sheet: str,
    parameter_list_file: Path,
    cost_root: Path,
    components_file: Path,
    output_paths: CanonicalOutputPaths,
    guardrails_file: Path = DEFAULT_GUARDRAILS_FILE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Load or rebuild the independent canonical cache under an explicit mode."""

    valid_modes = {"cache", "refresh", "refresh_and_save"}
    if mode not in valid_modes:
        raise ValueError(f"DATA_LOAD_MODE must be one of {sorted(valid_modes)}")
    if mode == "cache":
        if not output_paths.archive_file.is_file():
            raise FileNotFoundError(
                f"Canonical cache not found: {output_paths.archive_file}. "
                "Use DATA_LOAD_MODE='refresh' or 'refresh_and_save'."
            )
        cached = pd.read_csv(output_paths.archive_file)
        guardrail_limits, _ = load_guardrails(guardrails_file)
        cached = add_guardrail_diagnostics(cached, guardrail_limits)
        return cached, pd.DataFrame(), pd.DataFrame(), "canonical cache"

    inventory = pd.read_excel(inventory_file, sheet_name=inventory_sheet)
    inventory = resolve_inventory_model_years(inventory, cost_root=cost_root)
    parameter_table = pd.read_csv(parameter_list_file)
    if "Parameter Name" not in parameter_table:
        raise ValueError("Parameter list must contain 'Parameter Name'")
    parameter_names = parameter_table["Parameter Name"].dropna().astype(str).str.strip().tolist()
    specs = load_component_specs(components_file)
    population_standards = lock_existing_observation_standards(
        build_observation_population_standards(
            inventory,
            cost_root=cost_root,
            specs=specs,
        ),
        output_paths.observation_populations_file,
    )
    archive, components, failures = refresh_canonical_archive(
        inventory,
        cost_root=cost_root,
        parameter_names=parameter_names,
        specs=specs,
        population_standards=population_standards,
    )
    guardrail_limits, guardrail_metadata = load_guardrails(guardrails_file)
    archive = add_guardrail_diagnostics(archive, guardrail_limits)
    exclusions = canonical_objective_exclusions(archive, components)
    if mode == "refresh_and_save":
        ensure_output_layout(output_paths)
        cpu.atomic_write_csv(archive, output_paths.archive_file, index=False)
        cpu.atomic_write_csv(components, output_paths.component_metrics_file, index=False)
        cpu.atomic_write_csv(failures, output_paths.failures_file, index=False)
        cpu.atomic_write_csv(
            population_standards,
            output_paths.observation_populations_file,
            index=False,
        )
        cpu.atomic_write_csv(
            exclusions, output_paths.objective_exclusions_file, index=False
        )
        objectives = archive[[column for column in [
            "Run Name", "Cost File", "dstart_year", *OBJECTIVE_COLUMNS,
            COMPARABLE_COST_COLUMN, CHRP_DIAGNOSTIC_COLUMN,
            "Required Components", "Valid Required Components",
            "Objective Status", "Objective Version",
        ] if column in archive]]
        cpu.atomic_write_csv(objectives, output_paths.objective_file, index=False)
        _atomic_write_json(
            {
                "objective_version": OBJECTIVE_VERSION,
                "objective_columns": list(OBJECTIVE_COLUMNS),
                "cache_is_independent_of_legacy_mo_bio": True,
                "cache_file": str(output_paths.archive_file),
                "ddof": 0,
                "canonical_component_count": 12,
                "cost_aggregation": "sum_weighted_components_divided_by_12",
                "model_coverage_policy": "complete against the standard annual population",
                "component_weighting": "normalized_mse_times_weight_squared",
                "bottom_ph_objective": "normalized_rmse_including_bias",
                "chrp_policy": "equal-weight collocated pairs pooled into matching PLT surface nutrients",
                "continuation_comparison": COMPARABLE_COST_COLUMN,
                "observation_population_policy": "first accepted annual modal fingerprint is locked; larger count breaks initial ties",
                "objective_exclusions_file": str(output_paths.objective_exclusions_file),
                "observation_populations_file": str(output_paths.observation_populations_file),
                "historical_policy": "retain all objective-valid runs regardless of future candidate policy",
                "future_advection_policy": "Upstream3 horizontal and Centered4 vertical for every tracer",
                "components_file": str(components_file),
                "components_sha256": cpu.file_sha256(components_file),
                "guardrails_file": str(guardrails_file),
                "guardrails_sha256": guardrail_metadata["guardrails_sha256"],
                "guardrail_reference_study": guardrail_metadata.get("reference_study"),
                "guardrail_reference_year": guardrail_metadata.get("reference_year"),
                "inventory_file": str(inventory_file),
                "parameter_list_file": str(parameter_list_file),
                "cost_root": str(cost_root),
                "output_root": str(output_paths.root),
                "generated_utc": cpu.utc_now_text(),
            },
            output_paths.manifest_file,
        )
        description = "fresh source files; canonical cache replaced"
    else:
        description = "fresh source files; canonical cache left unchanged"
    return archive, components, failures, description


def pooled_linked_year_components(
    matched_archive: pd.DataFrame,
    specs: Sequence[ComponentSpec],
    *,
    cost_root: Path | str | None = None,
) -> pd.DataFrame:
    """Pool raw pairs only within complete cross-year parameter matches.

    These rows are diagnostics.  They never replace the annual objectives used
    as Optuna trial values.
    """

    from netCDF4 import Dataset

    required_columns = {
        "Run Name",
        "Cost File",
        "dstart_year",
        "Parameter Match Group",
        "Parameter Configuration Complete",
        "Cross-Year Parameter Match",
    }
    missing = sorted(required_columns - set(matched_archive.columns))
    if missing:
        return pd.DataFrame()
    selected = matched_archive.loc[
        matched_archive["Parameter Configuration Complete"]
        & matched_archive["Cross-Year Parameter Match"]
    ]
    records: list[dict[str, Any]] = []
    for group_id, members in selected.groupby("Parameter Match Group", sort=True):
        arrays: dict[str, dict[str, list[np.ndarray]]] = {
            spec.component: {"model": [], "observation": []} for spec in specs
        }
        errors: dict[str, list[str]] = {spec.component: [] for spec in specs}
        for _, member in members.iterrows():
            path = Path(str(member["Cost File"]))
            if cost_root is not None and not path.is_absolute():
                path = Path(cost_root) / path
            try:
                with Dataset(path, mode="r") as dataset:
                    for spec in specs:
                        try:
                            arrays[spec.component]["model"].append(
                                _variable_array(dataset, spec.model_variable, spec.depth).ravel()
                            )
                            arrays[spec.component]["observation"].append(
                                _variable_array(
                                    dataset, spec.observation_variable, spec.depth
                                ).ravel()
                            )
                        except (KeyError, ValueError, IndexError) as error:
                            errors[spec.component].append(str(error))
            except OSError as error:
                for spec in specs:
                    errors[spec.component].append(str(error))
        run_names = "|".join(members["Run Name"].astype(str))
        years = "|".join(
            map(
                str,
                sorted(
                    pd.to_numeric(members["dstart_year"], errors="coerce")
                    .dropna()
                    .astype(int)
                    .unique()
                ),
            )
        )
        combined_arrays: dict[str, dict[str, np.ndarray]] = {}
        source_results: dict[str, dict[str, Any]] = {}
        for spec in specs:
            values = arrays[spec.component]
            if errors[spec.component] or not values["model"]:
                combined_arrays[spec.component] = {
                    "model": np.array([]),
                    "observation": np.array([]),
                }
                source_results[spec.component] = calculate_component(
                    np.array([]), np.array([]), spec
                )
                source_results[spec.component]["status"] = (
                    "unavailable: " + "; ".join(errors[spec.component])
                )
                continue
            combined_arrays[spec.component] = {
                "model": np.concatenate(values["model"]),
                "observation": np.concatenate(values["observation"]),
            }
            source_results[spec.component] = calculate_component(
                combined_arrays[spec.component]["model"],
                combined_arrays[spec.component]["observation"],
                spec,
            )

        pooled_by_target: dict[str, list[ComponentSpec]] = {}
        for spec in specs:
            if spec.pool_into is not None:
                pooled_by_target.setdefault(spec.pool_into, []).append(spec)

        for spec in specs:
            result = source_results[spec.component]
            if spec.include_in_total:
                supplemental = [
                    item
                    for item in pooled_by_target.get(spec.component, [])
                    if int(
                        np.isfinite(
                            combined_arrays[item.component]["observation"]
                        ).sum()
                    )
                    > 0
                ]
                active = [spec, *supplemental]
                invalid = [
                    item
                    for item in active
                    if source_results[item.component]["status"] != "calculated"
                ]
                if invalid:
                    result = dict(result)
                    result["status"] = "invalid_source: " + "; ".join(
                        f"{item.component}={source_results[item.component]['status']}"
                        for item in invalid
                    )
                    result["weighted_contribution"] = np.nan
                else:
                    result = calculate_component(
                        np.concatenate(
                            [combined_arrays[item.component]["model"] for item in active]
                        ),
                        np.concatenate(
                            [
                                combined_arrays[item.component]["observation"]
                                for item in active
                            ]
                        ),
                        spec,
                    )
                result["pooled_source_components"] = "|".join(
                    item.component for item in active
                )
            records.append(
                {
                    "Parameter Match Group": group_id,
                    "Runs": run_names,
                    "Years": years,
                    "Annual Run Count": len(members),
                    **asdict(spec),
                    **result,
                }
            )
    return pd.DataFrame(records)


def _atomic_write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def write_audit(
    *,
    inventory_file: Path,
    inventory_sheet: str,
    cost_root: Path,
    legacy_cache: Path,
    priors_file: Path,
    components_file: Path,
    output_paths: CanonicalOutputPaths,
) -> pd.DataFrame:
    """Run and persist the read-only canonical audit products."""

    ensure_output_layout(output_paths)
    specs = load_component_specs(components_file)
    inventory = pd.read_excel(inventory_file, sheet_name=inventory_sheet)
    inventory = resolve_inventory_model_years(inventory, cost_root=cost_root)
    population_standards = lock_existing_observation_standards(
        build_observation_population_standards(
            inventory, cost_root=cost_root, specs=specs
        ),
        output_paths.observation_populations_file,
    )
    components, objectives, failures = audit_inventory(
        inventory,
        cost_root=cost_root,
        specs=specs,
        population_standards=population_standards,
    )
    archive = objectives.copy()
    if legacy_cache.is_file():
        parameters = pd.read_csv(legacy_cache)
        parameters = cpu.normalize_run_inventory_names(parameters)
        archive = objectives.merge(
            parameters.drop_duplicates("Run Name", keep="last"),
            on="Run Name",
            how="left",
            suffixes=("", " Legacy"),
            validate="one_to_one",
        )
    linked_components = pd.DataFrame()
    linked_comparisons = pd.DataFrame()
    if priors_file.is_file() and "dstart_year" in archive.columns:
        priors = cpu.load_parameter_priors(priors_file)
        archive = cpu.add_biological_parameter_match_groups(archive, priors)
        linked_components = pooled_linked_year_components(archive, specs)
        linked_comparisons = cpu.matched_year_comparisons(
            archive.loc[archive["Objective Status"].eq("valid")],
            objective_columns=OBJECTIVE_COLUMNS,
        )
    cpu.atomic_write_csv(components, output_paths.component_metrics_file, index=False)
    cpu.atomic_write_csv(objectives, output_paths.objective_file, index=False)
    cpu.atomic_write_csv(archive, output_paths.archive_file, index=False)
    cpu.atomic_write_csv(
        linked_components, output_paths.linked_year_components_file, index=False
    )
    cpu.atomic_write_csv(
        linked_comparisons, output_paths.linked_year_comparisons_file, index=False
    )
    cpu.atomic_write_csv(failures, output_paths.failures_file, index=False)
    exclusions = canonical_objective_exclusions(archive, components)
    cpu.atomic_write_csv(
        exclusions, output_paths.objective_exclusions_file, index=False
    )
    cpu.atomic_write_csv(
        population_standards,
        output_paths.observation_populations_file,
        index=False,
    )
    manifest = {
        "objective_version": OBJECTIVE_VERSION,
        "objective_columns": list(OBJECTIVE_COLUMNS),
        "annual_objectives": True,
        "ddof": 0,
        "canonical_component_count": 12,
        "cost_aggregation": "sum_weighted_components_divided_by_12",
        "model_coverage_policy": "complete against the standard annual population",
        "component_weighting": "normalized_mse_times_weight_squared",
        "bottom_ph_objective": "normalized_rmse_including_bias",
        "chrp_policy": "equal-weight collocated pairs pooled into matching PLT surface nutrients",
        "continuation_comparison": COMPARABLE_COST_COLUMN,
        "observation_population_policy": "first accepted annual modal fingerprint is locked; larger count breaks initial ties",
        "year_policy": "annual objectives; pooled pairs only for linked-year diagnostics",
        "components_file": str(components_file),
        "components_sha256": cpu.file_sha256(components_file),
        "inventory_file": str(inventory_file),
        "cost_root": str(cost_root),
        "legacy_cache_read_only": str(legacy_cache),
        "output_root": str(output_paths.root),
        "generated_utc": cpu.utc_now_text(),
    }
    _atomic_write_json(manifest, output_paths.manifest_file)
    return archive


def canonical_search_space(
    priors_file: Path,
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]], dict[str, Sequence[Any]]]:
    """Return the shared active parameter decisions used by canonical modes."""

    priors = cpu.load_parameter_priors(priors_file)
    active = priors.loc[priors["decision"].eq("active")]
    numeric = active.loc[active["parameter_type"].isin(["float", "integer"])]
    categorical = active.loc[active["parameter_type"].isin(["categorical", "boolean"])]
    numeric_bounds = {
        row.parameter: (float(row.proposed_low), float(row.proposed_high))
        for row in numeric.itertuples(index=False)
    }
    categorical_choices = {
        row.parameter: cpu.parse_prior_choices(row)
        for row in categorical.itertuples(index=False)
    }
    return priors, numeric_bounds, categorical_choices


def load_opening_trials(path: Path = DEFAULT_OPENING_TRIALS_FILE) -> list[dict[str, Any]]:
    """Load and validate one-time targeted trials for a new canonical study."""

    with Path(path).open("rb") as stream:
        payload = tomllib.load(stream)
    trials = payload.get("trials", [])
    if not isinstance(trials, list) or not trials:
        raise ValueError(f"Opening-trial file {path} must define at least one [[trials]] entry")
    required = {"key", "purpose", "source_run"}
    keys: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for entry in trials:
        missing = sorted(required.difference(entry))
        if missing:
            raise ValueError(f"Opening trial is missing fields {missing}: {entry}")
        key = str(entry["key"])
        if key in keys:
            raise ValueError(f"Duplicate opening-trial key {key!r}")
        keys.add(key)
        normalized.append({
            "key": key,
            "purpose": str(entry["purpose"]),
            "source_run": str(entry["source_run"]),
            "parameter_overrides": dict(entry.get("parameter_overrides", {})),
            "fixed_parameter_overrides": dict(entry.get("fixed_parameter_overrides", {})),
        })
    return normalized


def enqueue_opening_trials(
    study: Any,
    archive: pd.DataFrame,
    *,
    numeric_bounds: Mapping[str, Sequence[float]],
    categorical_choices: Mapping[str, Sequence[Any]],
    opening_trials_file: Path = DEFAULT_OPENING_TRIALS_FILE,
) -> pd.DataFrame:
    """Idempotently enqueue the explicitly approved CBN opening trials."""

    existing = {
        trial.user_attrs.get("Opening Trial Key"): trial
        for trial in study.trials
        if trial.user_attrs.get("Opening Trial Key")
    }
    records: list[dict[str, Any]] = []
    for specification in load_opening_trials(opening_trials_file):
        key = specification["key"]
        if key in existing:
            trial = existing[key]
            records.append({
                "Opening Trial Key": key,
                "Purpose": specification["purpose"],
                "Source Run": specification["source_run"],
                "Status": "already present",
                "Trial Number": trial.number,
                "Trial State": trial.state.name,
            })
            continue
        source = archive.loc[
            archive["Run Name"].astype(str).eq(specification["source_run"])
        ]
        if len(source) != 1:
            raise ValueError(
                f"Opening trial {key!r} requires exactly one source row "
                f"{specification['source_run']!r}; found {len(source)}"
            )
        row = source.iloc[0]
        overrides = specification["parameter_overrides"]
        params: dict[str, Any] = {}
        for parameter, bounds in numeric_bounds.items():
            value = overrides.get(parameter, row.get(parameter))
            value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
            if not np.isfinite(value):
                raise ValueError(f"Opening trial {key!r} has no finite {parameter!r}")
            if not (float(bounds[0]) <= float(value) <= float(bounds[1])):
                raise ValueError(
                    f"Opening trial {key!r} value {parameter}={value} is outside "
                    f"candidate bounds {tuple(bounds)}"
                )
            params[parameter] = float(value)
        for parameter, choices in categorical_choices.items():
            value = overrides.get(parameter, row.get(parameter))
            if value not in choices:
                raise ValueError(
                    f"Opening trial {key!r} value {parameter}={value!r} is not in "
                    f"{list(choices)!r}"
                )
            params[parameter] = value
        study.enqueue_trial(
            params,
            user_attrs={
                "Opening Trial Key": key,
                "Opening Trial Purpose": specification["purpose"],
                "Opening Trial Source Run": specification["source_run"],
                "Fixed Parameter Overrides": specification["fixed_parameter_overrides"],
                "Origin": "CBN targeted opening trial",
            },
        )
        queued = study.trials[-1]
        records.append({
            "Opening Trial Key": key,
            "Purpose": specification["purpose"],
            "Source Run": specification["source_run"],
            "Status": "enqueued",
            "Trial Number": queued.number,
            "Trial State": queued.state.name,
        })
    return pd.DataFrame(records)


def canonical_study_fingerprint(
    numeric_bounds: Mapping[str, Sequence[float]],
    categorical_choices: Mapping[str, Sequence[Any]],
    *,
    components_file: Path,
    guardrails_file: Path = DEFAULT_GUARDRAILS_FILE,
    seed: int,
    constant_liar: bool = True,
) -> str:
    sampler_settings = {
        "seed": seed,
        "n_startup_trials": 10,
        "multivariate": True,
        "constant_liar": constant_liar,
        "objective_version": OBJECTIVE_VERSION,
        "cost_aggregation": "sum_weighted_components_divided_by_12",
        "chrp_policy": "pool_equal_weight_pairs",
        "observation_population_policy": "standard_annual_fingerprint",
        "components_sha256": cpu.file_sha256(components_file),
        "guardrails_sha256": cpu.file_sha256(guardrails_file),
    }
    return cpu.search_space_fingerprint(
        OBJECTIVE_COLUMNS,
        numeric_bounds,
        categorical_choices,
        sampler_settings=sampler_settings,
    )


def create_or_load_canonical_study(
    *,
    output_paths: CanonicalOutputPaths,
    priors_file: Path,
    components_file: Path,
    guardrails_file: Path = DEFAULT_GUARDRAILS_FILE,
    study_name: str = DEFAULT_STUDY_NAME,
    seed: int = 42,
    constant_liar: bool = True,
) -> tuple[Any, pd.DataFrame, dict[str, tuple[float, float]], dict[str, Sequence[Any]], str]:
    """Load the isolated canonical study with full compatibility checks."""

    if not output_paths.study_writable:
        raise ValueError(
            f"Study database {output_paths.study_database.name!r} is archived and read-only "
            "in this workflow. Use direct diagnostic loading instead of a write mode."
        )

    try:
        import optuna  # noqa: F401
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Canonical study modes require the project's Python 3.11+ "
            "environment with Optuna installed."
        ) from error
    priors, numeric_bounds, categorical_choices = canonical_search_space(priors_file)
    if not numeric_bounds and not categorical_choices:
        raise ValueError(
            "No canonical parameters are active. Complete the review decisions "
            "before creating or loading a study."
        )
    fingerprint = canonical_study_fingerprint(
        numeric_bounds,
        categorical_choices,
        components_file=components_file,
        guardrails_file=guardrails_file,
        seed=seed,
        constant_liar=constant_liar,
    )
    study = cpu.create_or_load_multiobjective_study(
        study_name=study_name,
        storage=f"sqlite:///{output_paths.study_database}",
        objective_version=OBJECTIVE_VERSION,
        fingerprint=fingerprint,
        seed=seed,
        n_startup_trials=10,
        multivariate=True,
        constant_liar=constant_liar,
        constraints_func=canonical_guardrail_constraints,
        historical_numeric_import_policy="observed_support",
    )
    return study, priors, numeric_bounds, categorical_choices, fingerprint


def prepare_study(
    archive: pd.DataFrame,
    *,
    output_paths: CanonicalOutputPaths,
    priors_file: Path,
    components_file: Path,
    guardrails_file: Path = DEFAULT_GUARDRAILS_FILE,
    corrections_file: Path | None = None,
    study_name: str = DEFAULT_STUDY_NAME,
    seed: int = 42,
) -> pd.DataFrame:
    """Create/update the isolated study with completed canonical trials only."""

    study, priors, numeric_bounds, categorical_choices, _ = (
        create_or_load_canonical_study(
            output_paths=output_paths,
            priors_file=priors_file,
            components_file=components_file,
            guardrails_file=guardrails_file,
            study_name=study_name,
            seed=seed,
        )
    )
    corrected = archive.copy()
    guardrail_limits, guardrail_metadata = load_guardrails(guardrails_file)
    corrected = add_guardrail_diagnostics(corrected, guardrail_limits)
    if corrections_file is not None:
        issues = cpu.detect_data_quality_issues(corrected, priors)
        corrections = (
            cpu.load_corrections(corrections_file)
            if corrections_file.is_file()
            else pd.DataFrame(columns=cpu.CORRECTION_COLUMNS)
        )
        corrected, issue_table, correction_audit = cpu.apply_corrections(
            corrected, issues, corrections
        )
        cpu.atomic_write_csv(
            issue_table, output_paths.quality_issues_file, index=False
        )
        cpu.atomic_write_csv(
            correction_audit, output_paths.correction_audit_file, index=False
        )
    valid = corrected.loc[corrected["Objective Status"].eq("valid")].copy()
    valid["Evidence Origin"] = valid["Run Name"].map(optimizer_family)
    valid["Source Study"] = None
    valid["Source Trial Number"] = np.nan
    valid["Generation Sampler"] = None
    gp_mask = valid["Run Name"].astype(str).str.startswith("GPR_")
    gp_numbers = pd.to_numeric(
        valid.loc[gp_mask, "Run Name"].astype(str).str.extract(
            r"^GPR_(\d+)", expand=False
        ),
        errors="coerce",
    )
    valid.loc[gp_mask, "Source Study"] = np.where(
        gp_numbers.le(ARCHIVED_GP_MAX_TRIAL_NUMBER),
        "gp_canonical_rescue_v1",
        "gp_canonical_nit_v1",
    )
    valid.loc[gp_mask, "Generation Sampler"] = "GPSampler"
    valid.loc[gp_mask, "Source Trial Number"] = gp_numbers
    nit_mask = valid["Run Name"].astype(str).str.startswith(DEFAULT_RUN_NAME_PREFIX)
    valid.loc[nit_mask, "Source Study"] = DEFAULT_STUDY_NAME
    valid.loc[nit_mask, "Generation Sampler"] = "TPESampler"
    valid.loc[nit_mask, "Source Trial Number"] = pd.to_numeric(
        valid.loc[nit_mask, "Run Name"].astype(str).str.extract(
            rf"^{re.escape(DEFAULT_RUN_NAME_PREFIX)}(\d+)", expand=False
        ),
        errors="coerce",
    )
    cb3n_mask = valid["Run Name"].astype(str).str.startswith("CB3N_")
    valid.loc[cb3n_mask, "Source Study"] = "model_calibration_bio_canonical_v3_no3"
    valid.loc[cb3n_mask, "Generation Sampler"] = "TPESampler"
    valid.loc[cb3n_mask, "Source Trial Number"] = pd.to_numeric(
        valid.loc[cb3n_mask, "Run Name"].astype(str).str.extract(
            r"^CB3N_(\d+)", expand=False
        ),
        errors="coerce",
    )
    archived_nit_mask = valid["Run Name"].astype(str).str.startswith("CB2E1_")
    valid.loc[archived_nit_mask, "Source Study"] = ARCHIVED_NIT_STUDY_NAME
    valid.loc[archived_nit_mask, "Generation Sampler"] = "TPESampler"
    valid.loc[archived_nit_mask, "Source Trial Number"] = pd.to_numeric(
        valid.loc[archived_nit_mask, "Run Name"].astype(str).str.extract(
            r"^CB2E1_(\d+)", expand=False
        ),
        errors="coerce",
    )
    archived_v2_mask = valid["Run Name"].astype(str).str.startswith(
        "OPTUNA_BIO_CANONICAL_V2_"
    )
    valid.loc[archived_v2_mask, "Source Study"] = ARCHIVED_V2_STUDY_NAME
    valid.loc[archived_v2_mask, "Generation Sampler"] = "TPESampler"
    valid.loc[archived_v2_mask, "Source Trial Number"] = pd.to_numeric(
        valid.loc[archived_v2_mask, "Run Name"].astype(str).str.extract(
            r"^OPTUNA_BIO_CANONICAL_V2_(\d+)", expand=False
        ),
        errors="coerce",
    )
    support = cpu.historical_numeric_support_table(valid, numeric_bounds)
    imported = cpu.import_historical_multiobjective_trials(
        study,
        valid,
        numeric_bounds=numeric_bounds,
        categorical_choices=categorical_choices,
        objective_columns=OBJECTIVE_COLUMNS,
        objective_version=OBJECTIVE_VERSION,
        numeric_import_policy="observed_support",
        categorical_import_policy="compatible_only",
        origin_prefixes={
            prefix: label for prefix, label in OPTIMIZER_FAMILY_PREFIXES
        },
        trial_user_attr_columns=(
            COMPARABLE_COST_COLUMN,
            CHRP_DIAGNOSTIC_COLUMN,
            "Evidence Origin",
            "Source Study",
            "Source Trial Number",
            "Generation Sampler",
            GUARDRAIL_CONSTRAINTS_ATTR,
            GUARDRAIL_FEASIBLE_ATTR,
            GUARDRAIL_VIOLATIONS_ATTR,
        ),
        constraints_user_attr_key=GUARDRAIL_CONSTRAINTS_ATTR,
    )
    study.set_user_attr("Historical Import Completed", True)
    study.set_user_attr("Historical Import Last Updated UTC", cpu.utc_now_text())
    study.set_user_attr("Canonical Output Root", str(output_paths.root))
    study.set_user_attr("Canonical Component Count", 12)
    study.set_user_attr("Study Artifact Namespace", output_paths.artifact_namespace)
    study.set_user_attr("CHRP Policy", "pooled equal-weight collocated pairs")
    study.set_user_attr(
        "Observation Population Policy", "standard annual fingerprint"
    )
    study.set_user_attr("Guardrail Policy", guardrail_metadata["reference_policy"])
    study.set_user_attr("Guardrail Reference Study", guardrail_metadata["reference_study"])
    study.set_user_attr("Guardrail Reference Year", guardrail_metadata["reference_year"])
    study.set_user_attr("Guardrail Reference Runs", guardrail_metadata["reference_runs"])
    study.set_user_attr("Guardrail Limits", guardrail_limits)
    study.set_user_attr("Guardrails SHA256", guardrail_metadata["guardrails_sha256"])
    freeze_hypervolume_reference_from_history(study, valid)
    cpu.atomic_write_csv(imported, output_paths.historical_import_file, index=False)
    cpu.atomic_write_csv(support, output_paths.numeric_support_file, index=False)
    return imported


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("audit", "prepare-study"), nargs="?", default="audit"
    )
    parser.add_argument(
        "--inventory-file",
        type=Path,
        default=DEFAULT_OPTIMIZATION_ROOT / "FileNames.xlsx",
    )
    parser.add_argument("--inventory-sheet", default="Master")
    parser.add_argument("--cost-root", type=Path, default=DEFAULT_COST_ROOT)
    parser.add_argument(
        "--parameter-list",
        type=Path,
        default=DEFAULT_OPTIMIZATION_ROOT / "ParameterList copy.csv",
    )
    parser.add_argument(
        "--data-load-mode", choices=("cache", "refresh", "refresh_and_save"), default=None
    )
    parser.add_argument("--components-file", type=Path, default=DEFAULT_COMPONENTS_FILE)
    parser.add_argument("--guardrails-file", type=Path, default=DEFAULT_GUARDRAILS_FILE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--priors-file",
        type=Path,
        default=DEFAULT_PRIORS_FILE,
    )
    parser.add_argument(
        "--match-priors-file",
        type=Path,
        default=DEFAULT_CONFIG_ROOT / "parameter_priors.csv",
    )
    parser.add_argument(
        "--corrections-file",
        type=Path,
        default=DEFAULT_OPTIMIZATION_ROOT / "MO-BIO" / "quality_control" / "data_corrections.csv",
    )
    parser.add_argument("--study-name", default=DEFAULT_STUDY_NAME)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = CanonicalOutputPaths(args.output_root)
    mode = args.data_load_mode or ("refresh_and_save" if args.command == "audit" else "cache")
    archive, components, failures, description = load_or_refresh_canonical_cache(
        mode=mode,
        inventory_file=args.inventory_file,
        inventory_sheet=args.inventory_sheet,
        parameter_list_file=args.parameter_list,
        cost_root=args.cost_root,
        components_file=args.components_file,
        output_paths=paths,
        guardrails_file=args.guardrails_file,
    )
    if args.match_priors_file.is_file():
        archive = cpu.add_biological_parameter_match_groups(
            archive, cpu.load_parameter_priors(args.match_priors_file)
        )
        linked = cpu.matched_year_comparisons(
            archive.loc[archive["Objective Status"].eq("valid")],
            objective_columns=OBJECTIVE_COLUMNS,
        )
        if mode == "cache" and paths.linked_year_components_file.is_file():
            pooled = pd.read_csv(paths.linked_year_components_file)
        else:
            pooled = pooled_linked_year_components(
                archive, load_component_specs(args.components_file), cost_root=args.cost_root
            )
        if mode == "refresh_and_save":
            cpu.atomic_write_csv(archive, paths.archive_file, index=False)
            cpu.atomic_write_csv(linked, paths.linked_year_comparisons_file, index=False)
            cpu.atomic_write_csv(pooled, paths.linked_year_components_file, index=False)
    print(f"Canonical audit: {paths.root}")
    print(f"Data source: {description}")
    print(
        f"Valid objectives: {int(archive['Objective Status'].eq('valid').sum())} "
        f"of {len(archive)} inventory rows"
    )
    excluded_runs = archive.loc[
        archive["Objective Status"].ne("valid"), "Run Name"
    ].dropna().nunique()
    if excluded_runs:
        print(
            f"WARNING: {excluded_runs} runs were excluded from canonical objectives. "
            f"Review {paths.objective_exclusions_file}"
        )
    if args.command == "prepare-study":
        imported = prepare_study(
            archive,
            output_paths=paths,
            priors_file=args.priors_file,
            components_file=args.components_file,
            guardrails_file=args.guardrails_file,
            corrections_file=args.corrections_file,
            study_name=args.study_name,
            seed=args.seed,
        )
        counts = imported["Import Status"].value_counts().to_dict()
        print(f"Canonical study: {paths.study_database}")
        print(f"Historical import: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
