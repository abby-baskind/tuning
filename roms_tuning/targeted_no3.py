"""Analysis and safety helpers for targeted canonical NO3 repair batches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
from typing import Any

import numpy as np
import pandas as pd


ACTIVE_PARAMETERS = (
    "reg1", "reg2", "beta1", "beta2", "akz1", "akz2", "akno3s1",
    "akno3s2", "bgamma4", "bgamma5", "bgamma5s", "bgamma6", "bgamma7",
    "wsd", "bnit", "bdenit",
)

PROCESS_FAMILIES = {
    "Direct NO3 production or uptake": (
        "akno3s1", "akno3s2", "bgamma7", "bnit", "bdenit",
    ),
    "Regenerated-nitrogen supply": (
        "reg1", "reg2", "bgamma4", "bgamma5",
    ),
    "Food-web, aggregation, or export": (
        "beta1", "beta2", "akz1", "akz2", "bgamma5s", "bgamma6", "wsd",
    ),
}


def pooled_no3_metrics(components: pd.DataFrame) -> pd.DataFrame:
    """Calculate count-weighted surface/bottom NO3 RMSE and supporting metrics."""

    required = {
        "Run Name", "component", "status", "rmse", "bias", "observation_count",
    }
    missing = sorted(required.difference(components.columns))
    if missing:
        raise ValueError(f"Component table is missing columns: {missing}")
    selected = components.loc[
        components["component"].isin(["surface_no3", "bottom_no3"])
        & components["status"].eq("calculated")
    ].copy()
    if selected.empty:
        return pd.DataFrame(columns=[
            "Run Name", "Surface NO3 RMSE", "Bottom NO3 RMSE", "Pooled NO3 RMSE",
            "Surface NO3 Bias", "Bottom NO3 Bias", "Pooled NO3 Bias",
            "NO3 Observation Count",
        ])
    selected["rmse"] = pd.to_numeric(selected["rmse"], errors="coerce")
    selected["bias"] = pd.to_numeric(selected["bias"], errors="coerce")
    selected["observation_count"] = pd.to_numeric(
        selected["observation_count"], errors="coerce"
    )
    records: list[dict[str, Any]] = []
    for run_name, group in selected.groupby("Run Name"):
        by_component = group.drop_duplicates("component").set_index("component")
        if not {"surface_no3", "bottom_no3"}.issubset(by_component.index):
            continue
        counts = by_component.loc[
            ["surface_no3", "bottom_no3"], "observation_count"
        ].to_numpy(dtype=float)
        rmses = by_component.loc[
            ["surface_no3", "bottom_no3"], "rmse"
        ].to_numpy(dtype=float)
        biases = by_component.loc[
            ["surface_no3", "bottom_no3"], "bias"
        ].to_numpy(dtype=float)
        if not np.isfinite(np.r_[counts, rmses, biases]).all() or counts.sum() <= 0:
            continue
        records.append({
            "Run Name": run_name,
            "Surface NO3 RMSE": float(rmses[0]),
            "Bottom NO3 RMSE": float(rmses[1]),
            "Pooled NO3 RMSE": float(np.sqrt(np.sum(counts * rmses**2) / counts.sum())),
            "Surface NO3 Bias": float(biases[0]),
            "Bottom NO3 Bias": float(biases[1]),
            "Pooled NO3 Bias": float(np.sum(counts * biases) / counts.sum()),
            "NO3 Observation Count": int(counts.sum()),
        })
    return pd.DataFrame(records)


def bootstrap_spearman(
    frame: pd.DataFrame,
    parameters: Sequence[str],
    outcomes: Sequence[str],
    *,
    repeats: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Estimate Spearman associations and bootstrap confidence intervals."""

    rng = np.random.default_rng(random_state)
    records: list[dict[str, Any]] = []
    for outcome in outcomes:
        for parameter in parameters:
            paired = frame[[parameter, outcome]].apply(
                pd.to_numeric, errors="coerce"
            ).dropna()
            if len(paired) < 8 or paired[parameter].nunique() < 3:
                records.append({
                    "Outcome": outcome, "Parameter": parameter, "Runs": len(paired),
                    "Spearman": np.nan, "CI Low": np.nan, "CI High": np.nan,
                    "Stable Direction": False,
                })
                continue
            observed = float(paired[parameter].corr(paired[outcome], method="spearman"))
            boot = []
            values = paired.to_numpy(dtype=float)
            for _ in range(int(repeats)):
                sample = values[rng.integers(0, len(values), len(values))]
                sampled = pd.DataFrame(sample, columns=[parameter, outcome])
                if sampled[parameter].nunique() >= 2 and sampled[outcome].nunique() >= 2:
                    boot.append(sampled[parameter].corr(sampled[outcome], method="spearman"))
            low, high = (
                np.quantile(boot, [0.025, 0.975]) if boot else (np.nan, np.nan)
            )
            records.append({
                "Outcome": outcome,
                "Parameter": parameter,
                "Runs": len(paired),
                "Spearman": observed,
                "CI Low": float(low),
                "CI High": float(high),
                "Stable Direction": bool(np.isfinite(low) and (low > 0 or high < 0)),
            })
    return pd.DataFrame(records)


def local_parameter_contrasts(
    frame: pd.DataFrame,
    parameters: Sequence[str],
    outcome: str,
    bounds: Mapping[str, Sequence[float]],
    *,
    maximum_neighbor_distance: float = 0.45,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare nearest runs after excluding the parameter being assessed.

    Distance is calculated in candidate-bound-normalized space using all other
    active parameters.  The result is descriptive: small distance means a more
    credible local contrast, not a randomized causal experiment.
    """

    available = [name for name in parameters if name in frame and name in bounds]
    data = frame[["Run Name", outcome, *available]].copy()
    for column in [outcome, *available]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna().reset_index(drop=True)
    normalized = pd.DataFrame(index=data.index)
    for parameter in available:
        low, high = map(float, bounds[parameter])
        normalized[parameter] = (data[parameter] - low) / (high - low)
    pair_records: list[dict[str, Any]] = []
    for parameter in available:
        others = [name for name in available if name != parameter]
        if not others:
            continue
        matrix = normalized[others].to_numpy(dtype=float)
        for index in range(len(data)):
            distances = np.sqrt(np.mean((matrix - matrix[index]) ** 2, axis=1))
            distances[index] = np.inf
            neighbor = int(np.argmin(distances))
            delta_parameter = normalized.at[index, parameter] - normalized.at[neighbor, parameter]
            if abs(delta_parameter) < 0.05 or distances[neighbor] > maximum_neighbor_distance:
                continue
            delta_outcome = data.at[index, outcome] - data.at[neighbor, outcome]
            pair_records.append({
                "Parameter": parameter,
                "Run": data.at[index, "Run Name"],
                "Neighbor": data.at[neighbor, "Run Name"],
                "Neighbor Distance": float(distances[neighbor]),
                "Normalized Parameter Difference": float(delta_parameter),
                "Outcome Difference": float(delta_outcome),
                "Local Slope": float(delta_outcome / delta_parameter),
            })
    pairs = pd.DataFrame(pair_records)
    if pairs.empty:
        return pairs, pd.DataFrame(columns=[
            "Parameter", "Pairs", "Median Local Slope", "Direction Agreement",
            "Median Neighbor Distance",
        ])
    # A mirrored nearest-neighbor pair can occur twice; retain one orientation.
    pairs["Pair Key"] = pairs.apply(
        lambda row: "|".join(sorted([str(row["Run"]), str(row["Neighbor"])])), axis=1
    )
    pairs = pairs.drop_duplicates(["Parameter", "Pair Key"]).drop(columns="Pair Key")
    summary_records = []
    for parameter, group in pairs.groupby("Parameter"):
        slopes = group["Local Slope"]
        median = float(slopes.median())
        agreement = float((np.sign(slopes) == np.sign(median)).mean()) if median else 0.5
        summary_records.append({
            "Parameter": parameter,
            "Pairs": len(group),
            "Median Local Slope": median,
            "Direction Agreement": agreement,
            "Median Neighbor Distance": float(group["Neighbor Distance"].median()),
        })
    return pairs, pd.DataFrame(summary_records)


def parameter_value_recommendations(
    frame: pd.DataFrame,
    parameters: Sequence[str],
    bounds: Mapping[str, Sequence[float]],
    evidence: pd.DataFrame,
    anchor: pd.Series,
    *,
    outcome: str = "Pooled NO3 RMSE",
    good_fraction: float = 0.20,
    cost_column: str = "Canonical Cost",
    bottom_ph_column: str = "Canonical Bottom pH Objective",
    cost_guardrail: float = 2.1,
    bottom_ph_guardrail: float = 0.8,
    minimum_leaders: int = 5,
    minimum_balanced: int = 3,
    step_fraction: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Describe promising distributions and propose conservative test values.

    The best ``good_fraction`` of finite outcome values defines NO3 leaders.
    Balanced leaders also satisfy both scientific guardrails.  Suggestions are
    made only for moderate/high evidence, sufficient distinct support, and a
    distribution shift that agrees with the univariate direction.  Suggestions
    move only ``step_fraction`` of the distance from the anchor to the selected
    promising median; they never alter the supplied recipe table themselves.
    """

    if not 0 < good_fraction < 1:
        raise ValueError("good_fraction must be between zero and one")
    if not 0 < step_fraction <= 1:
        raise ValueError("step_fraction must be in (0, 1]")
    required = {outcome, cost_column, bottom_ph_column, *parameters}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Recommendation frame is missing columns: {missing}")
    groups = frame.copy()
    outcome_values = pd.to_numeric(groups[outcome], errors="coerce")
    cutoff = float(outcome_values.quantile(good_fraction))
    groups["NO3 Leader"] = outcome_values.le(cutoff)
    groups["Passes Guardrails"] = (
        pd.to_numeric(groups[cost_column], errors="coerce").le(cost_guardrail)
        & pd.to_numeric(groups[bottom_ph_column], errors="coerce").le(bottom_ph_guardrail)
    )
    groups["Balanced NO3 Leader"] = groups["NO3 Leader"] & groups["Passes Guardrails"]
    evidence_lookup = evidence.drop_duplicates("Parameter").set_index("Parameter")
    records: list[dict[str, Any]] = []
    for parameter in parameters:
        all_values = pd.to_numeric(groups[parameter], errors="coerce").dropna()
        leader_values = pd.to_numeric(
            groups.loc[groups["NO3 Leader"], parameter], errors="coerce"
        ).dropna()
        balanced_values = pd.to_numeric(
            groups.loc[groups["Balanced NO3 Leader"], parameter], errors="coerce"
        ).dropna()
        anchor_value = float(anchor[parameter])
        leader_low = float(leader_values.quantile(0.10)) if len(leader_values) else np.nan
        leader_high = float(leader_values.quantile(0.90)) if len(leader_values) else np.nan
        use_balanced = (
            len(balanced_values) >= minimum_balanced
            and balanced_values.nunique() >= min(3, minimum_balanced)
        )
        reference = balanced_values if use_balanced else leader_values
        reference_name = "Balanced NO3 leaders" if use_balanced else "NO3 leaders"
        reference_median = float(reference.median()) if len(reference) else np.nan
        tier = str(evidence_lookup.at[parameter, "Evidence tier"])
        association = float(evidence_lookup.at[parameter, "Spearman direction"])
        proposed_direction = np.sign(reference_median - anchor_value)
        supported_direction = -np.sign(association)  # Positive association favors a lower value.
        direction_agrees = bool(
            proposed_direction == 0
            or supported_direction == 0
            or proposed_direction == supported_direction
        )
        anchor_in_interval = bool(
            np.isfinite(leader_low) and leader_low <= anchor_value <= leader_high
        )
        enough_support = bool(
            len(leader_values) >= minimum_leaders and leader_values.nunique() >= 4
        )
        if tier not in {"High", "Moderate"}:
            status = "Low or uncertain evidence"
        elif not enough_support:
            status = "Insufficient distinct leader values"
        elif not direction_agrees:
            status = "Distribution conflicts with association direction"
        elif anchor_in_interval:
            status = "Anchor already inside promising interval"
        else:
            status = "Recommended for a controlled test"
        suggested = np.nan
        if status == "Recommended for a controlled test":
            low, high = map(float, bounds[parameter])
            suggested = float(np.clip(
                anchor_value + step_fraction * (reference_median - anchor_value), low, high
            ))
        records.append({
            "Parameter": parameter,
            "Evidence Tier": tier,
            "All Runs": len(all_values),
            "NO3 Leaders": len(leader_values),
            "Balanced Leaders": len(balanced_values),
            "Anchor Value": anchor_value,
            "Leader 10%": leader_low,
            "Leader Median": float(leader_values.median()) if len(leader_values) else np.nan,
            "Leader 90%": leader_high,
            "Balanced Median": (
                float(balanced_values.median()) if len(balanced_values) else np.nan
            ),
            "Reference Group": reference_name,
            "Reference Median": reference_median,
            "Suggested Test Value": suggested,
            "Direction Agrees": direction_agrees,
            "Recommendation Status": status,
            "NO3 Leader RMSE Cutoff": cutoff,
        })
    return groups, pd.DataFrame(records)


def build_targeted_candidates(
    anchor: pd.Series,
    recipes: Mapping[str, Mapping[str, float]],
    active_parameters: Sequence[str],
    bounds: Mapping[str, Sequence[float]],
) -> pd.DataFrame:
    """Resolve named parameter overrides against one complete anchor."""

    missing = [name for name in active_parameters if pd.isna(anchor.get(name))]
    if missing:
        raise ValueError(f"Anchor is missing active parameters: {missing}")
    outside = []
    for parameter in active_parameters:
        low, high = map(float, bounds[parameter])
        value = float(anchor[parameter])
        if not low <= value <= high:
            outside.append(f"{parameter}={value} outside [{low}, {high}]")
    if outside:
        raise ValueError(
            "Anchor contains values outside the current candidate bounds: "
            + "; ".join(outside)
        )
    records = []
    for recipe_name, overrides in recipes.items():
        unknown = sorted(set(overrides).difference(active_parameters))
        if unknown:
            raise ValueError(f"Recipe {recipe_name!r} has inactive parameters: {unknown}")
        record = {
            "Recipe": recipe_name,
            "Anchor Run": str(anchor["Run Name"]),
            **{name: float(anchor[name]) for name in active_parameters},
        }
        for parameter, value in overrides.items():
            low, high = map(float, bounds[parameter])
            value = float(value)
            if not low <= value <= high:
                raise ValueError(
                    f"Recipe {recipe_name!r}: {parameter}={value} is outside [{low}, {high}]"
                )
            record[parameter] = value
        record["Changed Parameters"] = "; ".join(overrides)
        records.append(record)
    result = pd.DataFrame(records)
    if result.duplicated(list(active_parameters)).any():
        duplicates = result.loc[result.duplicated(list(active_parameters), keep=False), "Recipe"]
        raise ValueError(f"Recipes resolve to duplicate configurations: {duplicates.tolist()}")
    return result


def configuration_key(
    values: Mapping[str, Any], active_parameters: Sequence[str]
) -> tuple[Any, ...]:
    """Return a stable comparison key for one complete numeric configuration."""

    return tuple(round(float(values[name]), 12) for name in active_parameters)


def duplicate_configuration_report(
    candidates: pd.DataFrame,
    active_parameters: Sequence[str],
    *,
    archive: pd.DataFrame | None = None,
    study: Any | None = None,
) -> pd.DataFrame:
    """Report exact matches against the archive and every Optuna trial state."""

    candidate_keys = {
        configuration_key(row, active_parameters): str(row["Recipe"])
        for _, row in candidates.iterrows()
    }
    records: list[dict[str, Any]] = []
    if archive is not None:
        usable = archive.dropna(subset=list(active_parameters))
        for _, row in usable.iterrows():
            key = configuration_key(row, active_parameters)
            if key in candidate_keys:
                records.append({
                    "Recipe": candidate_keys[key], "Source": "Archive",
                    "Match": str(row["Run Name"]), "State": "completed evidence",
                })
    if study is not None:
        for trial in study.trials:
            if not set(active_parameters).issubset(trial.params):
                continue
            key = configuration_key(trial.params, active_parameters)
            if key in candidate_keys:
                records.append({
                    "Recipe": candidate_keys[key], "Source": "Optuna",
                    "Match": f"trial {trial.number}", "State": trial.state.name,
                })
    return pd.DataFrame(records, columns=["Recipe", "Source", "Match", "State"])


def batch_fingerprint(
    candidates: pd.DataFrame,
    active_parameters: Sequence[str],
    *,
    batch_id: str,
    study_fingerprint: str,
) -> str:
    payload = {
        "batch_id": batch_id,
        "study_fingerprint": study_fingerprint,
        "candidates": [
            {
                "recipe": str(row["Recipe"]),
                "anchor": str(row["Anchor Run"]),
                "params": {name: float(row[name]) for name in active_parameters},
            }
            for _, row in candidates.iterrows()
        ],
    }
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def enqueue_targeted_candidates(
    study: Any,
    candidates: pd.DataFrame,
    active_parameters: Sequence[str],
    *,
    batch_id: str,
    batch_fingerprint_value: str,
    objective_version: str,
    study_fingerprint: str,
) -> pd.DataFrame:
    """Add validated candidates as WAITING trials; never ask or start them."""

    import optuna

    unresolved = [
        trial for trial in study.trials
        if trial.state in {optuna.trial.TrialState.RUNNING, optuna.trial.TrialState.WAITING}
    ]
    if unresolved:
        states = pd.Series([trial.state.name for trial in unresolved]).value_counts().to_dict()
        raise RuntimeError(f"Resolve existing RUNNING/WAITING trials before enqueueing: {states}")
    existing_batch = [
        trial for trial in study.trials
        if trial.user_attrs.get("Targeted Batch Fingerprint") == batch_fingerprint_value
    ]
    if existing_batch:
        raise RuntimeError("This targeted batch fingerprint already exists in the study")
    records = []
    for _, row in candidates.iterrows():
        params = {name: float(row[name]) for name in active_parameters}
        user_attrs = {
            "Origin": "Targeted NO3 repair",
            "Targeted Batch ID": batch_id,
            "Targeted Batch Fingerprint": batch_fingerprint_value,
            "Targeted Anchor Run": str(row["Anchor Run"]),
            "Targeted Recipe": str(row["Recipe"]),
            "Changed Parameters": str(row["Changed Parameters"]),
            "Objective Version": objective_version,
            "Search Space Fingerprint": study_fingerprint,
        }
        study.enqueue_trial(params, user_attrs=user_attrs, skip_if_exists=True)
        records.append({
            "Recipe": row["Recipe"], "Anchor Run": row["Anchor Run"],
            "State": "WAITING", "Targeted Batch ID": batch_id,
        })
    return pd.DataFrame(records)
