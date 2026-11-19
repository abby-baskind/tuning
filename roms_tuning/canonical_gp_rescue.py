#!/usr/bin/env python3
"""Isolated GPSampler rescue study for the annual canonical MO-BIO objective.

The production study is deliberately created only by an explicit
``prepare_study`` call.  This module reuses the canonical archive and objective
definition, but keeps GP trials, candidates, and provenance below
``GP-CANONICAL``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from . import candidate_parameter_utils as cpu
from . import canonical_mo_bio as cmo
from .paths import load_project_paths


ARCHIVED_STUDY_NAME = "gp_canonical_rescue_v1"
DEFAULT_STUDY_NAME = "gp_canonical_nit_v1"
DEFAULT_OUTPUT_ROOT = load_project_paths().optimization_root / "GP-CANONICAL"
DATABASE_NAME = "gp_canonical_nit_v1.db"
RUN_NAME_PREFIX = "GPR_"
ORIGIN = "GP Rescue"
ARTIFACT_NAMESPACE = "nit"
OBJECTIVE_VERSION = cmo.ARCHIVED_NIT_OBJECTIVE_VERSION
CANONICAL_COMPANION_STUDY = cmo.ARCHIVED_NIT_STUDY_NAME
N_STARTUP_TRIALS = 10
SUPPORTED_OPTUNA_PREFIX = "4.9."
HYPERVOLUME_ATTR = "Hypervolume Reference Point"
HYPERVOLUME_VERSION_ATTR = "Hypervolume Reference Version"
HYPERVOLUME_VERSION = "canonical_shared_v1"


@dataclass(frozen=True)
class GPRescueOutputPaths:
    root: Path
    database_name: str = DATABASE_NAME
    artifact_namespace: str | None = ARTIFACT_NAMESPACE

    def _study_subdirectory(self, parent: str) -> Path:
        directory = self.root / parent
        return directory / self.artifact_namespace if self.artifact_namespace else directory

    @property
    def audit_directory(self) -> Path:
        return self.root / "audit"

    @property
    def candidate_directory(self) -> Path:
        return self._study_subdirectory("candidates")

    @property
    def candidate_input_directory(self) -> Path:
        return self.candidate_directory / "input_files"

    @property
    def candidate_summary_file(self) -> Path:
        return self.candidate_directory / "gp_candidate_summary.csv"

    @property
    def figure_directory(self) -> Path:
        return self._study_subdirectory("figures")

    @property
    def optuna_directory(self) -> Path:
        return self.root / "optuna"

    @property
    def study_database(self) -> Path:
        return self.optuna_directory / self.database_name

    @property
    def provenance_directory(self) -> Path:
        return self._study_subdirectory("provenance")

    @property
    def quality_directory(self) -> Path:
        return self._study_subdirectory("quality_control")

    @property
    def effective_bounds_file(self) -> Path:
        return self.provenance_directory / "gp_effective_bounds.csv"

    @property
    def historical_import_file(self) -> Path:
        return self.provenance_directory / "gp_historical_import.csv"

    @property
    def trial_provenance_file(self) -> Path:
        return self.provenance_directory / "gp_trial_provenance.csv"

    @property
    def manifest_file(self) -> Path:
        return self.provenance_directory / "gp_study_manifest.json"

    @property
    def import_exclusions_file(self) -> Path:
        return self.quality_directory / "gp_import_exclusions.csv"

    @property
    def quality_issues_file(self) -> Path:
        return self.quality_directory / "gp_data_quality_issues.csv"

    @property
    def correction_audit_file(self) -> Path:
        return self.quality_directory / "gp_correction_audit.csv"


def ensure_output_layout(paths: GPRescueOutputPaths) -> None:
    for directory in (
        paths.audit_directory,
        paths.candidate_directory,
        paths.candidate_input_directory,
        paths.figure_directory,
        paths.optuna_directory,
        paths.provenance_directory,
        paths.quality_directory,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def _atomic_write_json(payload: Mapping[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", dir=output.parent, delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, output)


def corrected_archive(
    archive: pd.DataFrame,
    priors: pd.DataFrame,
    corrections_file: Path | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply the same reviewed correction ledger used by the canonical study."""

    if corrections_file is None:
        return archive.copy(), pd.DataFrame(), pd.DataFrame()
    issues = cpu.detect_data_quality_issues(archive, priors)
    corrections = (
        cpu.load_corrections(corrections_file)
        if corrections_file.is_file()
        else pd.DataFrame(columns=cpu.CORRECTION_COLUMNS)
    )
    return cpu.apply_corrections(archive.copy(), issues, corrections)


def eligible_archive(
    archive: pd.DataFrame,
    numeric_bounds: Mapping[str, Sequence[float]],
    categorical_choices: Mapping[str, Sequence[Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return complete annual observations and an explicit exclusion ledger."""

    required = {"Run Name", *cmo.OBJECTIVE_COLUMNS}
    missing = sorted(required.difference(archive.columns))
    if missing:
        raise ValueError(f"Canonical archive is missing columns: {missing}")
    active = [*numeric_bounds, *categorical_choices]
    records: list[dict[str, Any]] = []
    keep: list[bool] = []
    for _, row in archive.iterrows():
        reasons: list[str] = []
        if row.get("Objective Status") != "valid":
            reasons.append("objective status is not valid")
        for objective in cmo.OBJECTIVE_COLUMNS:
            value = pd.to_numeric(pd.Series([row.get(objective)]), errors="coerce").iloc[0]
            if not np.isfinite(value):
                reasons.append(f"missing {objective}")
        for parameter in active:
            if parameter not in row.index or pd.isna(row.get(parameter)):
                reasons.append(f"missing active parameter {parameter}")
        for parameter in numeric_bounds:
            value = pd.to_numeric(pd.Series([row.get(parameter)]), errors="coerce").iloc[0]
            if not np.isfinite(value):
                reasons.append(f"nonfinite active parameter {parameter}")
        for parameter, choices in categorical_choices.items():
            if parameter in row.index and pd.notna(row.get(parameter)) and row.get(parameter) not in choices:
                reasons.append(f"unknown category for {parameter}")
        selected = not reasons
        keep.append(selected)
        if not selected:
            records.append(
                {
                    "Run Name": row.get("Run Name"),
                    "Exclusion Reason": "; ".join(dict.fromkeys(reasons)),
                }
            )
    return archive.loc[keep].copy(), pd.DataFrame(
        records, columns=["Run Name", "Exclusion Reason"]
    )


def effective_bounds_table(
    eligible: pd.DataFrame,
    proposed_bounds: Mapping[str, Sequence[float]],
) -> pd.DataFrame:
    """Expand proposed numeric bounds to include all eligible observations."""

    if eligible.empty:
        raise ValueError("No eligible canonical trials are available for GP initialization")
    records: list[dict[str, Any]] = []
    for parameter, bounds in proposed_bounds.items():
        values = pd.to_numeric(eligible[parameter], errors="coerce")
        finite = values[np.isfinite(values)]
        if finite.empty:
            raise ValueError(f"No finite historical values are available for {parameter}")
        proposed_low, proposed_high = map(float, bounds)
        historical_low, historical_high = float(finite.min()), float(finite.max())
        effective_low = min(proposed_low, historical_low)
        effective_high = max(proposed_high, historical_high)
        records.append(
            {
                "Parameter": parameter,
                "Proposed Low": proposed_low,
                "Proposed High": proposed_high,
                "Historical Low": historical_low,
                "Historical High": historical_high,
                "Effective GP Low": effective_low,
                "Effective GP High": effective_high,
                "Expansion Below": proposed_low - effective_low,
                "Expansion Above": effective_high - proposed_high,
                "Historical Runs Outside Proposed Bounds": int(
                    ((finite < proposed_low) | (finite > proposed_high)).sum()
                ),
            }
        )
    return pd.DataFrame(records)


def bounds_from_table(table: pd.DataFrame) -> dict[str, tuple[float, float]]:
    required = {"Parameter", "Effective GP Low", "Effective GP High"}
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"Effective-bound table is missing columns: {missing}")
    return {
        str(row["Parameter"]): (
            float(row["Effective GP Low"]),
            float(row["Effective GP High"]),
        )
        for _, row in table.iterrows()
    }


def sampler_settings(seed: int) -> dict[str, Any]:
    return {
        "sampler": "GPSampler",
        "seed": int(seed),
        "n_startup_trials": N_STARTUP_TRIALS,
        "deterministic_objective": False,
        "candidate_batch_size": 1,
        "historical_numeric_import_policy": "historical_union",
        "objective_version": OBJECTIVE_VERSION,
        "canonical_companion_study": CANONICAL_COMPANION_STUDY,
        "cost_aggregation": "sum_weighted_components_divided_by_12",
        "chrp_policy": "pool_equal_weight_pairs",
    }


def study_fingerprint(
    numeric_bounds: Mapping[str, Sequence[float]],
    categorical_choices: Mapping[str, Sequence[Any]],
    *,
    priors_file: Path,
    components_file: Path,
    seed: int,
    optuna_version: str,
) -> str:
    settings = sampler_settings(seed)
    settings.update(
        {
            "optuna_version": optuna_version,
            "priors_sha256": cpu.file_sha256(priors_file),
            "components_sha256": cpu.file_sha256(components_file),
        }
    )
    return cpu.search_space_fingerprint(
        cmo.OBJECTIVE_COLUMNS,
        numeric_bounds,
        categorical_choices,
        sampler_settings=settings,
    )


def create_or_load_study(
    *,
    output_paths: GPRescueOutputPaths,
    numeric_bounds: Mapping[str, Sequence[float]],
    categorical_choices: Mapping[str, Sequence[Any]],
    priors_file: Path,
    components_file: Path,
    study_name: str = DEFAULT_STUDY_NAME,
    seed: int = 42,
) -> tuple[Any, str]:
    """Create/load the isolated GP study and enforce its frozen definition."""

    import optuna

    if not optuna.__version__.startswith(SUPPORTED_OPTUNA_PREFIX):
        raise RuntimeError(
            f"GP rescue is validated for Optuna {SUPPORTED_OPTUNA_PREFIX}x; "
            f"found {optuna.__version__}."
        )
    ensure_output_layout(output_paths)
    fingerprint = study_fingerprint(
        numeric_bounds,
        categorical_choices,
        priors_file=priors_file,
        components_file=components_file,
        seed=seed,
        optuna_version=optuna.__version__,
    )
    sampler = optuna.samplers.GPSampler(
        seed=seed,
        n_startup_trials=N_STARTUP_TRIALS,
        deterministic_objective=False,
    )
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{output_paths.study_database}",
        directions=["minimize", "minimize"],
        sampler=sampler,
        load_if_exists=True,
    )
    frozen_bounds = {key: [float(value[0]), float(value[1])] for key, value in sorted(numeric_bounds.items())}
    expected = {
        "Objective Version": OBJECTIVE_VERSION,
        "Search Space Fingerprint": fingerprint,
        "Sampler": "GPSampler",
        "Sampler Settings": sampler_settings(seed),
        "Optuna Version": optuna.__version__,
        "Historical Numeric Import Policy": "historical_union",
        "Effective Numeric Bounds": frozen_bounds,
        "Categorical Choices": {key: list(value) for key, value in sorted(categorical_choices.items())},
        "Canonical Companion Study": CANONICAL_COMPANION_STUDY,
        "Parameter Priors SHA256": cpu.file_sha256(priors_file),
        "Canonical Components SHA256": cpu.file_sha256(components_file),
    }
    for key, value in expected.items():
        stored = study.user_attrs.get(key)
        if stored is None:
            study.set_user_attr(key, value)
        elif stored != value:
            raise ValueError(
                f"GP study {key} mismatch. Stored={stored!r}; configured={value!r}. "
                "Use a new study version rather than changing the frozen definition."
            )
    return study, fingerprint


def load_study(
    output_paths: GPRescueOutputPaths,
    *,
    study_name: str = DEFAULT_STUDY_NAME,
    seed: int = 42,
) -> Any:
    """Load an existing rescue study with GPSampler restored for future asks."""

    import optuna

    if not output_paths.study_database.is_file():
        raise FileNotFoundError(f"GP rescue database does not exist: {output_paths.study_database}")
    if not optuna.__version__.startswith(SUPPORTED_OPTUNA_PREFIX):
        raise RuntimeError(
            f"GP rescue is validated for Optuna {SUPPORTED_OPTUNA_PREFIX}x; "
            f"found {optuna.__version__}."
        )
    sampler = optuna.samplers.GPSampler(
        seed=seed,
        n_startup_trials=N_STARTUP_TRIALS,
        deterministic_objective=False,
    )
    study = optuna.load_study(
        study_name=study_name,
        storage=f"sqlite:///{output_paths.study_database}",
        sampler=sampler,
    )
    expected = {
        "Objective Version": OBJECTIVE_VERSION,
        "Sampler": "GPSampler",
        "Optuna Version": optuna.__version__,
    }
    for key, value in expected.items():
        if study.user_attrs.get(key) != value:
            raise ValueError(
                f"GP study {key} mismatch. Stored={study.user_attrs.get(key)!r}; "
                f"configured={value!r}."
            )
    return study


def hypervolume_reference(study: Any) -> list[float]:
    """Apply the canonical TPE plot's existing 5%-beyond-maximum rule."""

    values = np.asarray(
        [trial.values[:2] for trial in study.trials if trial.values is not None and len(trial.values) >= 2],
        dtype=float,
    )
    if values.size == 0 or values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("Cannot freeze hypervolume reference without completed trials")
    values = values[np.isfinite(values).all(axis=1)]
    if not len(values):
        raise ValueError("Cannot freeze hypervolume reference without finite objectives")
    maximum = np.max(values, axis=0)
    reference = maximum * 1.05
    reference = np.where(reference > maximum, reference, maximum + 1.0)
    return [float(value) for value in reference]


def freeze_shared_hypervolume_reference(canonical_study: Any, gp_study: Any) -> list[float]:
    """Persist one reporting reference in both annual canonical studies."""

    reference = canonical_study.user_attrs.get(HYPERVOLUME_ATTR)
    if reference is None:
        reference = hypervolume_reference(canonical_study)
        canonical_study.set_user_attr(HYPERVOLUME_ATTR, reference)
        canonical_study.set_user_attr(HYPERVOLUME_VERSION_ATTR, HYPERVOLUME_VERSION)
    reference = [float(value) for value in reference]
    if len(reference) != 2 or not np.isfinite(reference).all():
        raise ValueError(f"Invalid stored canonical hypervolume reference: {reference!r}")
    stored_gp = gp_study.user_attrs.get(HYPERVOLUME_ATTR)
    if stored_gp is None:
        gp_study.set_user_attr(HYPERVOLUME_ATTR, reference)
        gp_study.set_user_attr(HYPERVOLUME_VERSION_ATTR, HYPERVOLUME_VERSION)
    elif [float(value) for value in stored_gp] != reference:
        raise ValueError("Canonical TPE and GP studies have different hypervolume references")
    return reference


def prepare_study(
    archive: pd.DataFrame,
    *,
    output_paths: GPRescueOutputPaths,
    priors_file: Path,
    components_file: Path,
    corrections_file: Path | None = None,
    canonical_study: Any | None = None,
    study_name: str = DEFAULT_STUDY_NAME,
    seed: int = 42,
) -> tuple[Any, pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Freeze the GP domain and idempotently import complete annual evidence."""

    priors, proposed_bounds, categorical_choices = cmo.canonical_search_space(priors_file)
    corrected, issues, correction_audit = corrected_archive(archive, priors, corrections_file)
    eligible, exclusions = eligible_archive(corrected, proposed_bounds, categorical_choices)
    eligible["Evidence Origin"] = eligible["Run Name"].map(cmo.optimizer_family)
    eligible["Source Study"] = None
    eligible["Source Trial Number"] = np.nan
    eligible["Generation Sampler"] = None
    gp_mask = eligible["Run Name"].astype(str).str.startswith(RUN_NAME_PREFIX)
    gp_numbers = pd.to_numeric(
        eligible.loc[gp_mask, "Run Name"].astype(str).str.extract(
            r"^GPR_(\d+)", expand=False
        ),
        errors="coerce",
    )
    eligible.loc[gp_mask, "Source Study"] = np.where(
        gp_numbers.le(cmo.ARCHIVED_GP_MAX_TRIAL_NUMBER),
        ARCHIVED_STUDY_NAME,
        DEFAULT_STUDY_NAME,
    )
    eligible.loc[gp_mask, "Generation Sampler"] = "GPSampler"
    eligible.loc[gp_mask, "Source Trial Number"] = gp_numbers
    tpe_mask = eligible["Run Name"].astype(str).str.startswith(cmo.DEFAULT_RUN_NAME_PREFIX)
    eligible.loc[tpe_mask, "Source Study"] = CANONICAL_COMPANION_STUDY
    eligible.loc[tpe_mask, "Generation Sampler"] = "TPESampler"
    eligible.loc[tpe_mask, "Source Trial Number"] = pd.to_numeric(
        eligible.loc[tpe_mask, "Run Name"].astype(str).str.extract(
            rf"^{re.escape(cmo.DEFAULT_RUN_NAME_PREFIX)}(\d+)", expand=False
        ),
        errors="coerce",
    )
    bounds_table = effective_bounds_table(eligible, proposed_bounds)
    effective_bounds = bounds_from_table(bounds_table)
    if output_paths.study_database.is_file():
        import optuna

        try:
            existing = optuna.load_study(
                study_name=study_name,
                storage=f"sqlite:///{output_paths.study_database}",
            )
        except KeyError:
            existing = None
        if existing is not None and "Effective Numeric Bounds" in existing.user_attrs:
            frozen = {
                key: (float(value[0]), float(value[1]))
                for key, value in existing.user_attrs["Effective Numeric Bounds"].items()
            }
            outside: list[str] = []
            for parameter, (low, high) in frozen.items():
                values = pd.to_numeric(eligible[parameter], errors="coerce")
                if ((values < low) | (values > high)).any():
                    outside.append(parameter)
            if outside:
                raise ValueError(
                    "New eligible observations fall outside the frozen GP bounds for "
                    f"{outside}. Create a new study version rather than expanding this study."
                )
            effective_bounds = frozen
            lookup = bounds_table.set_index("Parameter")
            for parameter, (low, high) in frozen.items():
                lookup.at[parameter, "Effective GP Low"] = low
                lookup.at[parameter, "Effective GP High"] = high
                lookup.at[parameter, "Expansion Below"] = lookup.at[parameter, "Proposed Low"] - low
                lookup.at[parameter, "Expansion Above"] = high - lookup.at[parameter, "Proposed High"]
            bounds_table = lookup.reset_index()
    study, fingerprint = create_or_load_study(
        output_paths=output_paths,
        numeric_bounds=effective_bounds,
        categorical_choices=categorical_choices,
        priors_file=priors_file,
        components_file=components_file,
        study_name=study_name,
        seed=seed,
    )
    imported = cpu.import_historical_multiobjective_trials(
        study,
        eligible,
        numeric_bounds=effective_bounds,
        categorical_choices=categorical_choices,
        objective_columns=cmo.OBJECTIVE_COLUMNS,
        objective_version=OBJECTIVE_VERSION,
        numeric_import_policy="candidate_bounds",
        origin_prefixes={
            prefix: label for prefix, label in cmo.OPTIMIZER_FAMILY_PREFIXES
        },
        trial_user_attr_columns=(
            cmo.COMPARABLE_COST_COLUMN,
            cmo.CHRP_DIAGNOSTIC_COLUMN,
            "Evidence Origin",
            "Source Study",
            "Source Trial Number",
            "Generation Sampler",
        ),
    )
    study.set_user_attr("Historical Import Completed", True)
    study.set_user_attr("Historical Import Last Updated UTC", cpu.utc_now_text())
    study.set_user_attr("GP Output Root", str(output_paths.root))
    if canonical_study is not None:
        freeze_shared_hypervolume_reference(canonical_study, study)

    ensure_output_layout(output_paths)
    cpu.atomic_write_csv(bounds_table, output_paths.effective_bounds_file, index=False)
    cpu.atomic_write_csv(imported, output_paths.historical_import_file, index=False)
    cpu.atomic_write_csv(exclusions, output_paths.import_exclusions_file, index=False)
    if not issues.empty:
        cpu.atomic_write_csv(issues, output_paths.quality_issues_file, index=False)
    if not correction_audit.empty:
        cpu.atomic_write_csv(correction_audit, output_paths.correction_audit_file, index=False)
    manifest = {
        "study_name": study_name,
        "database": str(output_paths.study_database),
        "objective_version": OBJECTIVE_VERSION,
        "objective_columns": list(cmo.OBJECTIVE_COLUMNS),
        "diagnostic_columns": [cmo.COMPARABLE_COST_COLUMN, cmo.CHRP_DIAGNOSTIC_COLUMN],
        "search_space_fingerprint": fingerprint,
        "effective_numeric_bounds": {key: list(value) for key, value in effective_bounds.items()},
        "categorical_choices": {key: list(value) for key, value in categorical_choices.items()},
        "sampler_settings": sampler_settings(seed),
        "optuna_version": study.user_attrs["Optuna Version"],
        "hypervolume_reference": study.user_attrs.get(HYPERVOLUME_ATTR),
        "priors_file": str(priors_file),
        "priors_sha256": cpu.file_sha256(priors_file),
        "components_file": str(components_file),
        "components_sha256": cpu.file_sha256(components_file),
        "created_or_updated_utc": cpu.utc_now_text(),
    }
    _atomic_write_json(manifest, output_paths.manifest_file)
    return study, imported, bounds_table, exclusions, fingerprint


def frozen_search_space(study: Any) -> tuple[dict[str, tuple[float, float]], dict[str, Sequence[Any]]]:
    numeric = {
        key: (float(value[0]), float(value[1]))
        for key, value in study.user_attrs["Effective Numeric Bounds"].items()
    }
    categorical = {
        key: tuple(value) for key, value in study.user_attrs.get("Categorical Choices", {}).items()
    }
    return numeric, categorical


def candidate_diagnostics(
    candidates: pd.DataFrame,
    archive: pd.DataFrame,
    *,
    effective_bounds: Mapping[str, Sequence[float]],
    proposed_bounds: Mapping[str, Sequence[float]],
) -> pd.DataFrame:
    """Describe novelty and use of expanded bounds for one proposed candidate."""

    rows: list[dict[str, Any]] = []
    parameters = list(effective_bounds)
    usable = archive.dropna(subset=[parameter for parameter in parameters if parameter in archive.columns]).copy()
    archived_names = set(archive.get("Run Name", pd.Series(dtype=str)).astype(str))
    for _, candidate in candidates.iterrows():
        nearest_name = None
        nearest_distance = np.nan
        exact = False
        if not usable.empty and all(parameter in usable for parameter in parameters):
            historical = usable[parameters].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            proposed = np.asarray([float(candidate[parameter]) for parameter in parameters])
            widths = np.asarray([float(effective_bounds[p][1]) - float(effective_bounds[p][0]) for p in parameters])
            widths = np.where(widths > 0, widths, 1.0)
            distances = np.sqrt(np.sum(((historical - proposed) / widths) ** 2, axis=1))
            nearest_position = int(np.nanargmin(distances))
            nearest_distance = float(distances[nearest_position])
            nearest_name = str(usable.iloc[nearest_position]["Run Name"])
            exact = bool(np.isclose(nearest_distance, 0.0, atol=1e-12))
        outside = [
            parameter
            for parameter, bounds in proposed_bounds.items()
            if not (float(bounds[0]) <= float(candidate[parameter]) <= float(bounds[1]))
        ]
        outside_details = [
            f"{parameter}={float(candidate[parameter]):.6g} "
            f"(TPE {float(proposed_bounds[parameter][0]):.6g}–"
            f"{float(proposed_bounds[parameter][1]):.6g})"
            for parameter in outside
        ]
        bdenit_value = pd.to_numeric(
            pd.Series([candidate.get("bdenit")]), errors="coerce"
        ).iloc[0]
        bdenit_caution = (
            "CAUTION: bdenit exceeds 3 under the post-change model code"
            if np.isfinite(bdenit_value) and float(bdenit_value) > 3.0
            else ""
        )
        rows.append(
            {
                "Run Name": candidate["Run Name"],
                "Trial Number": int(candidate["Trial Number"]),
                "Nearest Existing Run": nearest_name,
                "Normalized Nearest Distance": nearest_distance,
                "Exact Duplicate": exact,
                "Run Name Collision": str(candidate["Run Name"]) in archived_names,
                "Outside Original Proposed Bounds": "; ".join(outside),
                "Outside-Bound Details": "; ".join(outside_details),
                "bdenit Structural Caution": bdenit_caution,
                "Manual Review Required": bool(outside),
            }
        )
    return pd.DataFrame(rows)


def generate_candidate(
    study: Any,
    archive: pd.DataFrame,
    *,
    proposed_bounds: Mapping[str, Sequence[float]],
    target_year: int = 2005,
    trial_user_attrs: Mapping[str, Any] | None = None,
    maximum_duplicate_attempts: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ask for one nonduplicate GP candidate and record rescue provenance."""

    import optuna

    effective_bounds, categorical_choices = frozen_search_space(study)
    suffix = "" if int(target_year) == 2005 else f"_{int(target_year)}"
    context = {
        "Candidate Target Year": int(target_year),
        "Generation Sampler": "GPSampler",
        "Source Study": study.study_name,
        **dict(trial_user_attrs or {}),
    }
    for _ in range(maximum_duplicate_attempts):
        candidate = cpu.ask_candidate_trials(
            study,
            numeric_bounds=effective_bounds,
            categorical_choices=categorical_choices,
            count=1,
            run_name_prefix=RUN_NAME_PREFIX,
            run_name_suffix=suffix,
            objective_version=OBJECTIVE_VERSION,
            trial_user_attrs=context,
            origin=ORIGIN,
        )
        diagnostics = candidate_diagnostics(
            candidate,
            archive,
            effective_bounds=effective_bounds,
            proposed_bounds=proposed_bounds,
        )
        if not bool(
            diagnostics.iloc[0]["Exact Duplicate"]
            or diagnostics.iloc[0]["Run Name Collision"]
        ):
            return candidate, diagnostics
        trial_number = int(candidate.iloc[0]["Trial Number"])
        live = optuna.trial.Trial(study, study.trials[trial_number]._trial_id)
        reason = (
            "run name already exists in archive"
            if bool(diagnostics.iloc[0]["Run Name Collision"])
            else "exact existing parameter configuration"
        )
        live.set_user_attr("Rejection Reason", reason)
        study.tell(trial_number, state=optuna.trial.TrialState.FAIL)
    raise RuntimeError(
        "GPSampler repeatedly proposed an existing configuration or run name"
    )


def register_results(
    study: Any,
    archive: pd.DataFrame,
    *,
    commit: bool = False,
) -> pd.DataFrame:
    """Validate parameter identity and preview/complete the one running GP trial."""

    import optuna

    running = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.RUNNING]
    if len(running) > 1:
        raise ValueError(f"GP rescue permits one RUNNING trial; found {len(running)}")
    if not running:
        return pd.DataFrame(columns=["Trial Number", "Run Name", "Status"])
    frozen = running[0]
    run_name = frozen.user_attrs.get("Run Name")
    matches = archive.loc[archive["Run Name"].astype(str).eq(str(run_name))]
    if len(matches) != 1:
        return pd.DataFrame(
            [{"Trial Number": frozen.number, "Run Name": run_name, "Status": "results unavailable"}]
        )
    row = matches.iloc[0]
    if row.get("Objective Status") != "valid":
        return pd.DataFrame(
            [{"Trial Number": frozen.number, "Run Name": run_name, "Status": "objectives incomplete"}]
        )
    mismatches = []
    for parameter, expected in frozen.params.items():
        observed = row.get(parameter)
        if pd.isna(observed):
            mismatches.append(parameter)
        elif isinstance(expected, (int, float, np.integer, np.floating)):
            if not np.isclose(float(observed), float(expected), rtol=1e-9, atol=1e-12):
                mismatches.append(parameter)
        elif observed != expected:
            mismatches.append(parameter)
    if mismatches:
        raise ValueError(f"Archived GP parameters do not match trial {frozen.number}: {mismatches}")
    values = [float(row[column]) for column in cmo.OBJECTIVE_COLUMNS]
    status = "ready to complete"
    if commit:
        live = optuna.trial.Trial(study, frozen._trial_id)
        live.set_user_attr("Actual Run Name", run_name)
        for column in (cmo.COMPARABLE_COST_COLUMN, cmo.CHRP_DIAGNOSTIC_COLUMN):
            value = row.get(column)
            live.set_user_attr(column, None if pd.isna(value) else float(value))
        model_year = pd.to_numeric(pd.Series([row.get("dstart_year")]), errors="coerce").iloc[0]
        if np.isfinite(model_year):
            live.set_user_attr("Model Year", int(model_year))
        for column in ("Cost File", "Station File"):
            value = row.get(column)
            if pd.notna(value):
                live.set_user_attr(column, str(value))
        study.tell(frozen.number, values)
        status = "completed"
    return pd.DataFrame(
        [{
            "Trial Number": frozen.number,
            "Run Name": run_name,
            cmo.OBJECTIVE_COLUMNS[0]: values[0],
            cmo.OBJECTIVE_COLUMNS[1]: values[1],
            cmo.COMPARABLE_COST_COLUMN: row.get(cmo.COMPARABLE_COST_COLUMN),
            "Status": status,
        }]
    )


def fail_running_trial(study: Any, *, reason: str) -> int:
    """Explicitly abandon the sole running rescue trial with a recorded reason."""

    import optuna

    running = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.RUNNING]
    if len(running) != 1:
        raise ValueError(f"Expected exactly one RUNNING GP trial; found {len(running)}")
    frozen = running[0]
    live = optuna.trial.Trial(study, frozen._trial_id)
    live.set_user_attr("Failure Reason", str(reason))
    live.set_user_attr("Failed UTC", cpu.utc_now_text())
    study.tell(frozen.number, state=optuna.trial.TrialState.FAIL)
    return int(frozen.number)
