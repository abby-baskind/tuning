"""Controlled OPTUNA_66 bridge and chlorophyll-ratio experiment.

This workflow intentionally lives outside the active CB3N study.  It queues a
fixed, reviewable batch in a dedicated Optuna database and uses the archived
OPTUNA_66 parameter row as the complete ROMS-input anchor.  Only ``bdenit``,
``wsp``, ``Chl2cs1_m``, and ``Chl2cs2_m`` vary within the batch.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from . import candidate_parameter_utils as cpu
from .canonical_mo_bio import (
    GUARDRAIL_CONSTRAINTS_ATTR,
    GUARDRAIL_FEASIBLE_ATTR,
    GUARDRAIL_VIOLATIONS_ATTR,
    OBJECTIVE_COLUMNS,
    OBJECTIVE_VERSION,
    add_guardrail_diagnostics,
)
from .paths import load_project_paths


STUDY_NAME = "optuna66_bridge_chl_v1"
DATABASE_NAME = f"{STUDY_NAME}.db"
BATCH_ID = "OPTUNA66_BRIDGE_CHL_2005_BATCH_01"
ANCHOR_RUN = "OPTUNA_66"
ORIGIN = "Controlled OPTUNA_66 bridge/chlorophyll experiment"
EXPERIMENT_PARAMETERS = ("bdenit", "wsp", "Chl2cs1_m", "Chl2cs2_m")
EXPECTED_ANCHOR_FACTORS = {
    "bdenit": 7.16146577690652,
    "wsp": 0.4,
    "Chl2cs1_m": 0.02,
    "Chl2cs2_m": 0.04,
}
EXPERIMENT_BOUNDS = {
    "bdenit": (3.0, EXPECTED_ANCHOR_FACTORS["bdenit"]),
    "wsp": (0.1, 0.4),
    "Chl2cs1_m": (0.004, 0.04),
    "Chl2cs2_m": (0.004, 0.04),
}
BIOLOGICAL_TNU2_PARAMETER = "nl_tnu2_tracer9"
BIOLOGICAL_ADVECTION_PARAMETER = "tracer9_advection_scheme"
BIOLOGICAL_ADVECTION_CATEGORY = "Upstream3_Centered4"
BIOLOGICAL_TRACER_COUNT = 15
BIOLOGICAL_ADVECTION_SCHEMES = {
    "Upstream3_Centered4": ("Upstream3", "Centered4"),
}
ADVECTION_INPUT_CODES = {"Upstream3": "U3", "Centered4": "C4"}


@dataclass(frozen=True)
class ExperimentPaths:
    """Isolated artifacts for the controlled experiment."""

    canonical_root: Path

    @property
    def root(self) -> Path:
        return self.canonical_root / "experiments" / STUDY_NAME

    @property
    def database(self) -> Path:
        return self.root / "optuna" / DATABASE_NAME

    @property
    def candidate_manifest(self) -> Path:
        return self.root / "candidates" / "optuna66_experiment_manifest.csv"

    @property
    def input_directory(self) -> Path:
        return self.root / "candidates" / "input_files"

    @property
    def written_file_manifest(self) -> Path:
        return self.root / "candidates" / "written_input_files.csv"


def load_batch_spec(path: Path | str) -> pd.DataFrame:
    """Load and validate the ten-run controlled design."""

    spec = pd.read_csv(path)
    required = {
        "run_name", "recipe", "experiment_membership", "rationale",
        *EXPERIMENT_PARAMETERS,
    }
    missing = sorted(required.difference(spec.columns))
    if missing:
        raise ValueError(f"Experiment specification is missing columns: {missing}")
    if len(spec) != 10:
        raise ValueError(f"Expected exactly 10 experiment rows; found {len(spec)}")
    for column in ("run_name", "recipe"):
        if spec[column].isna().any() or spec[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Experiment specification has blank {column!r} values")
        if spec[column].duplicated().any():
            raise ValueError(f"Experiment specification has duplicate {column!r} values")
    for parameter, (low, high) in EXPERIMENT_BOUNDS.items():
        values = pd.to_numeric(spec[parameter], errors="coerce")
        if values.isna().any():
            raise ValueError(f"Experiment parameter {parameter!r} must be numeric")
        outside = ~values.between(float(low), float(high), inclusive="both")
        if outside.any():
            bad = spec.loc[outside, ["run_name", parameter]].to_dict("records")
            raise ValueError(f"Experiment parameter {parameter!r} is outside bounds: {bad}")
        spec[parameter] = values.astype(float)
    if spec[list(EXPERIMENT_PARAMETERS)].duplicated().any():
        raise ValueError("Experiment factor combinations must be unique")
    reproductions = spec.loc[spec["recipe"].eq("optuna66_reproduction")]
    if len(reproductions) != 1:
        raise ValueError("The batch must contain exactly one OPTUNA_66 reproduction")
    for parameter, expected in EXPECTED_ANCHOR_FACTORS.items():
        observed = float(reproductions.iloc[0][parameter])
        if observed != float(expected):
            raise ValueError(
                f"Reproduction {parameter}={observed!r}, expected {expected!r}"
            )
    return spec.reset_index(drop=True)


def select_anchor(archive: pd.DataFrame, run_name: str = ANCHOR_RUN) -> pd.Series:
    """Return the unique complete OPTUNA_66 parameter row."""

    if "Run Name" not in archive:
        raise ValueError("Archive is missing the 'Run Name' column")
    matches = archive.loc[archive["Run Name"].astype(str).eq(run_name)]
    if len(matches) != 1:
        raise ValueError(f"Expected one anchor {run_name!r}; found {len(matches)}")
    anchor = matches.iloc[0]
    required = [
        *cpu.OPTICS_PARAMETERS,
        *cpu.SEDIMENT_PARAMETERS,
        BIOLOGICAL_TNU2_PARAMETER,
    ]
    missing = [name for name in required if name not in anchor.index or pd.isna(anchor[name])]
    if missing:
        raise ValueError(f"Anchor {run_name!r} lacks complete ROMS parameters: {missing}")
    for parameter, expected in EXPECTED_ANCHOR_FACTORS.items():
        observed = float(anchor[parameter])
        if observed != float(expected):
            raise ValueError(
                f"Anchor {run_name!r} has {parameter}={observed!r}; expected {expected!r}"
            )
    return anchor


def batch_fingerprint(spec: pd.DataFrame, anchor: pd.Series) -> str:
    """Hash the full resolved scientific design, including the anchor vector."""

    parameters = [*cpu.OPTICS_PARAMETERS, *cpu.SEDIMENT_PARAMETERS]
    payload = {
        "study_name": STUDY_NAME,
        "batch_id": BATCH_ID,
        "objective_version": OBJECTIVE_VERSION,
        "objective_columns": list(OBJECTIVE_COLUMNS),
        "anchor_run": ANCHOR_RUN,
        "anchor_parameters": {name: float(anchor[name]) for name in parameters},
        "anchor_biological_tnu2": float(anchor[BIOLOGICAL_TNU2_PARAMETER]),
        "biological_advection_category": BIOLOGICAL_ADVECTION_CATEGORY,
        "candidates": spec[["run_name", "recipe", *EXPERIMENT_PARAMETERS]].to_dict("records"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def resolved_candidate_table(spec: pd.DataFrame, anchor: pd.Series) -> pd.DataFrame:
    """Resolve every test against OPTUNA_66 and expose all ROMS input values."""

    rows: list[dict[str, Any]] = []
    template_parameters = [*cpu.OPTICS_PARAMETERS, *cpu.SEDIMENT_PARAMETERS]
    for index, candidate in spec.iterrows():
        row: dict[str, Any] = {
            "Run Name": str(candidate["run_name"]),
            "Trial Number": int(index),
            "Recipe": str(candidate["recipe"]),
            "Experiment Membership": str(candidate["experiment_membership"]),
            "Rationale": str(candidate["rationale"]),
        }
        row.update({name: float(anchor[name]) for name in template_parameters})
        row.update({name: float(candidate[name]) for name in EXPERIMENT_PARAMETERS})
        row[BIOLOGICAL_TNU2_PARAMETER] = float(anchor[BIOLOGICAL_TNU2_PARAMETER])
        row[BIOLOGICAL_ADVECTION_PARAMETER] = BIOLOGICAL_ADVECTION_CATEGORY
        rows.append(row)
    return pd.DataFrame(rows)


def create_and_queue_study(
    paths: ExperimentPaths,
    spec: pd.DataFrame,
    anchor: pd.Series,
) -> tuple[Any, pd.DataFrame]:
    """Create the dedicated study and idempotently enqueue the fixed batch."""

    import optuna

    fingerprint = batch_fingerprint(spec, anchor)
    paths.database.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=f"sqlite:///{paths.database}",
        directions=["minimize", "minimize"],
        sampler=optuna.samplers.RandomSampler(seed=42),
        load_if_exists=True,
    )
    expected_attrs = {
        "Objective Version": OBJECTIVE_VERSION,
        "Batch ID": BATCH_ID,
        "Batch Fingerprint": fingerprint,
        "Anchor Run": ANCHOR_RUN,
        "Origin": ORIGIN,
        "Experiment Parameters": list(EXPERIMENT_PARAMETERS),
        "Model Year": 2005,
        "Initialization Policy": "common_initial_condition",
        "Biological Advection Policy": "U3 horizontal / C4 vertical for all 15 biological tracers",
    }
    for key, value in expected_attrs.items():
        stored = study.user_attrs.get(key)
        if stored is None:
            study.set_user_attr(key, value)
        elif stored != value:
            raise ValueError(
                f"Experiment study {key} mismatch: stored={stored!r}, expected={value!r}"
            )

    if study.trials:
        observed = {
            trial.user_attrs.get("Experiment Recipe") for trial in study.trials
        }
        expected = set(spec["recipe"].astype(str))
        if len(study.trials) != len(spec) or observed != expected:
            raise RuntimeError(
                "The experiment database contains a partial or different batch; "
                "do not append or repair it manually."
            )
    else:
        for _, row in spec.iterrows():
            params = {name: float(row[name]) for name in EXPERIMENT_PARAMETERS}
            user_attrs = {
                "Run Name": str(row["run_name"]),
                "Study Run Name": str(row["run_name"]),
                "Origin": ORIGIN,
                "Objective Version": OBJECTIVE_VERSION,
                "Batch ID": BATCH_ID,
                "Batch Fingerprint": fingerprint,
                "Anchor Run": ANCHOR_RUN,
                "Experiment Recipe": str(row["recipe"]),
                "Experiment Membership": str(row["experiment_membership"]),
                "Rationale": str(row["rationale"]),
                "Candidate Target Year": 2005,
                "Initialization Policy": "common_initial_condition",
                "Initialization Source Run": None,
            }
            study.enqueue_trial(params, user_attrs=user_attrs, skip_if_exists=False)

    manifest = resolved_candidate_table(spec, anchor)
    states = {trial.user_attrs.get("Run Name"): trial.state.name for trial in study.trials}
    manifest.insert(2, "Trial State", manifest["Run Name"].map(states))
    manifest.insert(3, "Study Name", STUDY_NAME)
    manifest.insert(4, "Batch ID", BATCH_ID)
    manifest.insert(5, "Batch Fingerprint", fingerprint)
    paths.candidate_manifest.parent.mkdir(parents=True, exist_ok=True)
    cpu.atomic_write_csv(manifest, paths.candidate_manifest, index=False)
    return study, manifest


def activate_waiting_batch(study: Any) -> pd.DataFrame:
    """Move the complete queued batch to RUNNING and materialize fixed params."""

    import optuna

    waiting = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.WAITING]
    running = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.RUNNING]
    if running:
        raise RuntimeError("Experiment already has RUNNING trials; refusing a second activation")
    if len(waiting) != 10:
        raise RuntimeError(f"Expected 10 WAITING trials before activation; found {len(waiting)}")
    distributions = {
        name: optuna.distributions.FloatDistribution(float(bounds[0]), float(bounds[1]))
        for name, bounds in EXPERIMENT_BOUNDS.items()
    }
    rows = []
    for _ in waiting:
        trial = study.ask(fixed_distributions=distributions)
        rows.append(
            {
                "Run Name": trial.user_attrs["Run Name"],
                "Trial Number": trial.number,
                "Trial State": "RUNNING",
                "Recipe": trial.user_attrs["Experiment Recipe"],
                **{name: float(trial.params[name]) for name in EXPERIMENT_PARAMETERS},
            }
        )
    return pd.DataFrame(rows)


def running_batch_table(study: Any) -> pd.DataFrame:
    """Return the complete active batch, including after a recoverable restart."""

    import optuna

    running = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.RUNNING]
    if len(running) != 10:
        raise RuntimeError(f"Expected 10 RUNNING experiment trials; found {len(running)}")
    return pd.DataFrame(
        [
            {
                "Run Name": trial.user_attrs["Run Name"],
                "Trial Number": trial.number,
                "Trial State": "RUNNING",
                "Recipe": trial.user_attrs["Experiment Recipe"],
                **{name: float(trial.params[name]) for name in EXPERIMENT_PARAMETERS},
            }
            for trial in running
        ]
    )


def write_running_inputs(
    study: Any,
    anchor: pd.Series,
    *,
    optics_template: Path | str,
    sediment_template: Path | str,
    output_directory: Path | str,
    remote_sediment_directory: str,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Render ROMS inputs for the already activated controlled batch."""

    import optuna

    running = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.RUNNING]
    if len(running) != 10:
        raise RuntimeError(f"Expected 10 RUNNING experiment trials; found {len(running)}")
    candidates = pd.DataFrame(
        [
            {
                "Run Name": trial.user_attrs["Run Name"],
                "Trial Number": trial.number,
                **trial.params,
            }
            for trial in running
        ]
    )
    fixed_values = {
        name: float(anchor[name])
        for name in [*cpu.OPTICS_PARAMETERS, *cpu.SEDIMENT_PARAMETERS]
        if name not in EXPERIMENT_PARAMETERS
    }
    fixed_values[BIOLOGICAL_TNU2_PARAMETER] = float(anchor[BIOLOGICAL_TNU2_PARAMETER])
    fixed_values[BIOLOGICAL_ADVECTION_PARAMETER] = BIOLOGICAL_ADVECTION_CATEGORY
    optics_texts, sediment_texts = cpu.build_candidate_input_texts(
        candidates,
        optics_template=optics_template,
        sediment_template=sediment_template,
        optics_parameters=cpu.OPTICS_PARAMETERS,
        sediment_parameters=cpu.SEDIMENT_PARAMETERS,
        fixed_values=fixed_values,
        biological_tnu2_parameter=BIOLOGICAL_TNU2_PARAMETER,
        biological_advection_parameter=BIOLOGICAL_ADVECTION_PARAMETER,
        biological_advection_schemes=BIOLOGICAL_ADVECTION_SCHEMES,
        advection_input_codes=ADVECTION_INPUT_CODES,
        biological_tracer_count=BIOLOGICAL_TRACER_COUNT,
        remote_sediment_directory=remote_sediment_directory,
    )
    cpu.validate_biological_advection_texts(
        optics_texts,
        horizontal_code="U3",
        vertical_code="C4",
        biological_tracer_count=BIOLOGICAL_TRACER_COUNT,
    )
    return cpu.write_candidate_input_files(
        optics_texts, sediment_texts, output_directory, overwrite=overwrite
    )


def build_experiment_result_frame(
    objectives: pd.DataFrame,
    components: pd.DataFrame,
    guardrail_limits: Mapping[str, float],
    *,
    run_names: Iterable[str],
) -> pd.DataFrame:
    """Build objective and guardrail records suitable for Optuna registration."""

    selected_names = {str(name) for name in run_names}
    objective_rows = objectives.loc[
        objectives["Run Name"].astype(str).isin(selected_names)
    ].copy()
    component_rows = components.loc[
        components["Run Name"].astype(str).isin(selected_names)
    ].copy()
    mse = component_rows.pivot_table(
        index="Run Name", columns="component", values="normalized_mse", aggfunc="last"
    )
    mse.columns = [f"Canonical Component: {column}" for column in mse.columns]
    result = objective_rows.merge(mse.reset_index(), on="Run Name", how="left")
    return add_guardrail_diagnostics(result, guardrail_limits)


def register_experiment_results(study: Any, result_frame: pd.DataFrame) -> pd.DataFrame:
    """Complete matching RUNNING trials using audited objectives and constraints."""

    return cpu.synchronize_running_trials(
        study,
        result_frame,
        objective_columns=OBJECTIVE_COLUMNS,
        run_map=None,
        study_name=STUDY_NAME,
        trial_user_attr_columns=(
            GUARDRAIL_CONSTRAINTS_ATTR,
            GUARDRAIL_FEASIBLE_ATTR,
            GUARDRAIL_VIOLATIONS_ATTR,
        ),
        commit=True,
    )


def experiment_metric_tables(
    objectives: pd.DataFrame,
    components: pd.DataFrame,
    *,
    run_names: Iterable[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return objective, dimensional-RMSE, and normalized-RMSE review tables."""

    selected_names = [str(name) for name in run_names]
    objective_columns = [
        column for column in ["Run Name", *OBJECTIVE_COLUMNS, "Objective Status"]
        if column in objectives
    ]
    overview = objectives.loc[
        objectives["Run Name"].astype(str).isin(selected_names), objective_columns
    ].copy()
    order = {name: index for index, name in enumerate(selected_names)}
    overview["_order"] = overview["Run Name"].map(order)
    overview = overview.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    selected = components.loc[
        components["Run Name"].astype(str).isin(selected_names)
        & components["include_in_total"].eq(True)
    ].copy()
    present_names = [
        name for name in selected_names
        if selected["Run Name"].astype(str).eq(name).any()
    ]
    labels = selected["label"].fillna(selected["component"]).astype(str)
    selected["Target"] = labels
    dimensional = selected.pivot_table(
        index="Run Name", columns="Target", values="rmse", aggfunc="last"
    ).reindex(present_names)
    normalized = selected.pivot_table(
        index="Run Name", columns="Target", values="normalized_rmse", aggfunc="last"
    ).reindex(present_names)
    return overview, dimensional, normalized


def build_parser() -> argparse.ArgumentParser:
    project_paths = load_project_paths()
    canonical_root = project_paths.optimization_root / "MO-BIO-CANONICAL"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "prepare-study", "start-batch", "status"))
    parser.add_argument(
        "--batch-spec",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config" / "optuna66_bridge_chl_batch.csv",
    )
    parser.add_argument(
        "--archive-file",
        type=Path,
        default=canonical_root / "audit" / "v3_no3" / "canonical_analysis_archive.csv",
    )
    parser.add_argument("--canonical-root", type=Path, default=canonical_root)
    parser.add_argument(
        "--optics-template",
        type=Path,
        default=(
            project_paths.optimization_root
            / "Candidate_Input_Files"
            / "bio_UMAINE15_sediment_optics_OPTUNA_66.in"
        ),
    )
    parser.add_argument(
        "--sediment-template",
        type=Path,
        default=(
            project_paths.optimization_root
            / "Candidate_Input_Files"
            / "bio_UMAINE15_sedmodel_OPTUNA_66.in"
        ),
    )
    parser.add_argument(
        "--remote-sediment-directory",
        default="/home/abaskind_uri_edu/ROMS_forcing_files/input_files/OPTUNA",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = load_batch_spec(args.batch_spec)
    archive = pd.read_csv(args.archive_file, low_memory=False)
    anchor = select_anchor(archive)
    paths = ExperimentPaths(args.canonical_root)

    if args.command == "plan":
        print(resolved_candidate_table(spec, anchor)[
            ["Run Name", "Recipe", *EXPERIMENT_PARAMETERS]
        ].to_string(index=False))
        return 0

    if not paths.database.is_file() and args.command == "status":
        print(f"Experiment study has not been prepared: {paths.database}")
        return 0

    if args.command == "prepare-study":
        study, manifest = create_and_queue_study(paths, spec, anchor)
        print(f"Prepared {study.study_name}: {paths.database}")
        print(manifest[["Run Name", "Trial Number", "Trial State", "Recipe"]].to_string(index=False))
        return 0

    import optuna

    study = optuna.load_study(
        study_name=STUDY_NAME, storage=f"sqlite:///{paths.database}"
    )
    if args.command == "status":
        counts = pd.Series([trial.state.name for trial in study.trials]).value_counts()
        print(counts.rename("Trials").to_string())
        return 0

    if not args.optics_template.is_file():
        raise FileNotFoundError(f"Missing optics template: {args.optics_template}")
    if not args.sediment_template.is_file():
        raise FileNotFoundError(f"Missing sediment template: {args.sediment_template}")
    state_counts = pd.Series([trial.state.name for trial in study.trials]).value_counts().to_dict()
    if state_counts == {"WAITING": 10}:
        activated = activate_waiting_batch(study)
    elif state_counts == {"RUNNING": 10}:
        # Input rendering may be safely retried after a process interruption.
        activated = running_batch_table(study)
    else:
        raise RuntimeError(
            "start-batch requires one complete WAITING or RUNNING batch; "
            f"observed states={state_counts}"
        )
    written = write_running_inputs(
        study,
        anchor,
        optics_template=args.optics_template,
        sediment_template=args.sediment_template,
        output_directory=paths.input_directory,
        remote_sediment_directory=args.remote_sediment_directory,
        overwrite=args.overwrite,
    )
    cpu.atomic_write_csv(written, paths.written_file_manifest, index=False)
    print(activated.to_string(index=False))
    print(f"Wrote {len(written)} input pairs to {paths.input_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
