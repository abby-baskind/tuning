"""Read-only tables, selection rules, and plots for recurring tuning updates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import re
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paths import ProjectPaths


OBJECTIVES = ("Canonical Cost", "Canonical Bottom pH Objective")
ACTIVE_PARAMETER_COLUMNS = (
    "reg1", "reg2", "beta1", "beta2", "akz1", "akz2", "akno3s1",
    "akno3s2", "bgamma4", "bgamma5", "bgamma5s", "bgamma6", "bgamma7",
    "wsd", "bnit", "bdenit",
)
ORIGIN_COLORS = {
    "Chlorophyll bridge experiment": "#168A82",
    "Tree Structured Parzen Estimator - NO3 weighted v.1.": "#2F5597",
    "Dave's Runs": "#9E1B32", #
    "Tree Structured Parzen Estimator - NO3 weighted v.2.": "#F28E2B",
    "Tree Structured Parzen Estimator - pH and DO weighted": "#69C747", #
    "Gaussian Process": "#8064B3", #
    "Tree Structured Parzen Estimator": "#E75480", #
    "LHS": "#C49A5A", #
    "Manual": "#737373", #
}
RUN_MARKERS = ("o", "s", "^", "D", "P", "X", "v", "<", ">", "h")
NBFSMN_MODEL_STATIONS = {
    "BR": "BR (mean)",
    "MV": "MV (mean)",
    "QP": "QP (mean)",
    "TW": "TW (mean)",
    "GB": "GB (mean)",
    "GD": "GSO Dock",
    "PD": "PD (mean)",
    "CP": "CP (mean)",
    "NP": "NP (mean)",
    "PP": "PP (mean)",
    "MH": "MH (mean)",
    "SR": "SR (mean)",
}
FOCUS_VARIABLES = (
    "temperature", "salinity", "oxygen", "ph", "chlorophyll",
)
FOCUS_VARIABLE_LABELS = {
    "temperature": "Temperature",
    "salinity": "Salinity",
    "oxygen": "Dissolved oxygen",
    "ph": "pH",
    "chlorophyll": "Total chlorophyll",
}
FOCUS_VARIABLE_UNITS = {
    "temperature": r"$^\circ$C",
    "salinity": "PSU",
    "oxygen": r"mmol m$^{-3}$",
    "ph": "NBS scale",
    "chlorophyll": r"mg Chl m$^{-3}$",
}


def run_color_map(run_names: Sequence[str]) -> dict[str, Any]:
    """Assign distinct categorical colors to an arbitrary ordered run list."""

    names = list(dict.fromkeys(map(str, run_names)))
    if not names:
        return {}
    if len(names) <= 10:
        colors = plt.get_cmap("tab10").colors[:len(names)]
    else:
        # Use the darker member of each tab20 pair before the related lighter
        # colors, which keeps the first ten entries maximally distinct.
        palette = plt.get_cmap("tab20").colors
        order = list(range(0, 20, 2)) + list(range(1, 20, 2))
        colors = [palette[index] for index in order]
        if len(names) > len(colors):
            colors.extend(plt.get_cmap("hsv")(np.linspace(0, 1, len(names) - len(colors), endpoint=False)))
    return dict(zip(names, colors))


def artifact_paths(paths: ProjectPaths) -> dict[str, Path]:
    """Return the maintained canonical artifacts used by the update."""

    root = paths.optimization_root / "MO-BIO-CANONICAL"
    return {
        "root": root,
        "archive": root / "cache" / "Model_Run_Summary_Bio_Canonical.csv",
        "objectives": root / "audit" / "canonical_run_objectives.csv",
        "components": root / "audit" / "canonical_component_metrics.csv",
        "provenance": root / "provenance" / "v2_nit" / "canonical_trial_provenance.csv",
        "candidates": root / "candidates" / "v2_nit" / "canonical_candidate_summary.csv",
    }


def load_update_tables(paths: ProjectPaths) -> dict[str, pd.DataFrame]:
    """Load update artifacts without changing caches, studies, or outputs."""

    files = artifact_paths(paths)
    required = ("archive", "objectives", "components", "provenance", "candidates")
    missing = [str(files[name]) for name in required if not files[name].is_file()]
    if missing:
        raise FileNotFoundError("Missing canonical update artifacts:\n" + "\n".join(missing))
    return {name: pd.read_csv(files[name]) for name in required}


def origin_group(run_name: Any, origin: Any = None) -> str:
    """Collapse detailed provenance into meeting-sized origin groups."""

    run = str(run_name)
    source = "" if pd.isna(origin) else str(origin)
    if run.startswith(("O66X_", "C6CHL_")):
        return "Chlorophyll bridge experiment"
    if run.startswith("Dave"):
        return "Dave's Runs"
    if (
        run.startswith(("CB3N_", "CBN_"))
        or "nitrate-guarded" in source.lower()
        or source in {"CBN targeted opening trial", "Canonical CBN TPE"}
    ):
        return "Tree Structured Parzen Estimator - NO3 weighted v.2."
    if run.startswith("CB2E1_") or "nitrogen" in source.lower():
        return "Tree Structured Parzen Estimator - NO3 weighted v.1."
    if run.startswith(("OPTUNA_BIO_CANONICAL_", "OPTUNA_BIO_CANONICAL_V2_")):
        return "Tree Structured Parzen Estimator - pH and DO weighted"
    if run.startswith("GPR_") or source == "GP":
        return "Gaussian Process"
    if run.startswith("LHS") or source == "LHS":
        return "LHS"
    if run.startswith(("OPTUNA_", "OPTUNA_BIO_MO_")) or "TPE" in source:
        return "Tree Structured Parzen Estimator"
    return "Manual"


def objective_table(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Attach trial order and broad provenance to valid objective rows."""

    objectives = tables["objectives"].copy()
    provenance = tables["provenance"].copy()
    columns = [c for c in ("Run Name", "Trial Number", "Origin", "State") if c in provenance]
    provenance = provenance[columns].drop_duplicates("Run Name", keep="last")
    result = objectives.merge(provenance, on="Run Name", how="left")
    if "dstart_year" not in result:
        result["dstart_year"] = result["Run Name"].astype(str).str.extract(r"_(20\d{2})$")[0]
    result["Origin Group"] = [
        origin_group(run, origin)
        for run, origin in zip(result["Run Name"], result.get("Origin", pd.Series(index=result.index)))
    ]
    for column in (*OBJECTIVES, "Trial Number", "dstart_year"):
        if column in result:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def pareto_mask(frame: pd.DataFrame, columns: Sequence[str] = OBJECTIVES) -> pd.Series:
    """Mark finite rows not strictly dominated on all minimization objectives."""

    values = frame[list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    finite = np.isfinite(values).all(axis=1)
    selected = np.zeros(len(frame), dtype=bool)
    for index in np.flatnonzero(finite):
        competitors = values[finite]
        selected[index] = not np.any(
            np.all(competitors <= values[index], axis=1)
            & np.any(competitors < values[index], axis=1)
        )
    return pd.Series(selected, index=frame.index)


def select_comparison_runs(
    objectives: pd.DataFrame,
    *,
    pinned: Sequence[str] = (),
    recent_prefix: str = "CB2E1_",
    recent_count: int = 2,
) -> pd.DataFrame:
    """Select a compact, auditable cohort of top, recent, and pinned runs."""

    valid = objectives.dropna(subset=list(OBJECTIVES)).copy()
    roles: dict[str, list[str]] = {}

    def add(run: str, role: str) -> None:
        roles.setdefault(str(run), []).append(role)

    if not valid.empty:
        add(valid.loc[valid[OBJECTIVES[0]].idxmin(), "Run Name"], "Best overall cost")
        add(valid.loc[valid[OBJECTIVES[1]].idxmin(), "Run Name"], "Best bottom pH")
        front = valid.loc[pareto_mask(valid)].copy()
        if not front.empty:
            scaled = np.zeros((len(front), 2), dtype=float)
            for position, column in enumerate(OBJECTIVES):
                low, high = front[column].min(), front[column].max()
                scaled[:, position] = 0 if high == low else (front[column] - low) / (high - low)
            add(front.iloc[int(np.argmin(np.linalg.norm(scaled, axis=1)))]["Run Name"], "Balanced front")
        recent = valid.loc[valid["Run Name"].astype(str).str.startswith(recent_prefix)].copy()
        if "Trial Number" in recent:
            recent = recent.sort_values("Trial Number")
        for run in recent.tail(int(recent_count))["Run Name"]:
            add(run, "Recent evaluated run")
    available = set(objectives["Run Name"].astype(str))
    for run in pinned:
        if str(run) in available:
            add(str(run), "Pinned comparison")
    records = [{"Run Name": run, "Selection Role": "; ".join(dict.fromkeys(value))}
               for run, value in roles.items()]
    selected = pd.DataFrame(records)
    if selected.empty:
        return selected
    return selected.merge(objectives, on="Run Name", how="left")


def available_parameter_rows(
    tables: Mapping[str, pd.DataFrame], run_names: Sequence[str]
) -> pd.DataFrame:
    """Return candidate or archive parameters for requested runs."""

    sources = [tables["candidates"], tables["archive"]]
    combined = pd.concat(
        [source[[c for c in ("Run Name", *ACTIVE_PARAMETER_COLUMNS) if c in source]].copy()
         for source in sources], ignore_index=True, sort=False,
    ).drop_duplicates("Run Name", keep="first")
    return combined.loc[combined["Run Name"].astype(str).isin(map(str, run_names))].copy()


def plot_search_space(
    previous_priors: pd.DataFrame,
    current_priors: pd.DataFrame,
    trials: pd.DataFrame,
    *,
    anchor_run: str | None = None,
) -> plt.Figure:
    """Plot old/current active ranges and selected trial positions."""

    def active(frame: pd.DataFrame) -> pd.DataFrame:
        data = frame.loc[frame["decision"].eq("active")].copy()
        return data.set_index("parameter")

    old, current = active(previous_priors), active(current_priors)
    parameters = [name for name in ACTIVE_PARAMETER_COLUMNS if name in current.index]
    trial_names = list(trials["Run Name"].astype(str))
    trial_colors = run_color_map([name for name in trial_names if name != anchor_run])
    fig, ax = plt.subplots(figsize=(12, max(7, .52 * len(parameters))))
    y = np.arange(len(parameters))
    for row, parameter in enumerate(parameters):
        low = float(current.at[parameter, "proposed_low"])
        high = float(current.at[parameter, "proposed_high"])
        if parameter in old.index:
            old_low = (float(old.at[parameter, "proposed_low"]) - low) / (high - low)
            old_high = (float(old.at[parameter, "proposed_high"]) - low) / (high - low)
            ax.plot([old_low, old_high], [row + .13, row + .13], color="0.65", lw=5,
                    solid_capstyle="round", label="Previous range" if row == 0 else None)
        ax.plot([0, 1], [row - .13, row - .13], color="#56B4E9", lw=6,
                solid_capstyle="round", label="Current range" if row == 0 else None)
        for position, (_, trial) in enumerate(trials.iterrows()):
            value = pd.to_numeric(trial.get(parameter), errors="coerce")
            if pd.isna(value):
                continue
            normalized = (float(value) - low) / (high - low)
            run = str(trial["Run Name"])
            if anchor_run and run == anchor_run:
                ax.scatter(normalized, row - .13, s=90, facecolor="white", edgecolor="black",
                           marker="o", linewidth=1.5, zorder=5, label="Anchor" if row == 0 else None)
            else:
                index = [name for name in trial_names if name != anchor_run].index(run)
                ax.scatter(normalized, row - .13 + (index % 4 - 1.5) * .035, s=52,
                           color=trial_colors[run], marker=RUN_MARKERS[index % len(RUN_MARKERS)],
                           edgecolor="white", linewidth=.5,
                           zorder=6, label=run if row == 0 else None)
        ax.text(-.025, row - .13, f"{low:g}", ha="right", va="center", fontsize=8, color="#0072B2")
        ax.text(1.025, row - .13, f"{high:g}", ha="left", va="center", fontsize=8, color="#0072B2")
    ax.set_yticks(y, parameters)
    ax.invert_yaxis()
    ax.set_xlim(-.12, 1.12)
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Position within current parameter range")
    ax.set_title(r"Change in parameter search space and locations of recent $\mathrm{NO_3}$ trials")
    ax.grid(axis="x", alpha=.2)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_objective_progress(
    objectives: pd.DataFrame,
    *,
    highlight_runs: Sequence[str] = (),
) -> plt.Figure:
    """Plot cumulative best cost and bottom-pH objective by completed trial."""

    data = objectives.dropna(subset=["Trial Number", *OBJECTIVES]).sort_values("Trial Number")
    highlights = data.loc[data["Run Name"].astype(str).isin(map(str, highlight_runs))].copy()
    highlight_colors = run_color_map(highlight_runs)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    colors = ("#0072B2", "#D55E00")
    for ax, column, color in zip(axes, OBJECTIVES, colors):
        ax.step(data["Trial Number"], data[column].cummin(), where="post", color=color, lw=2.4)
        nitrogen = data.loc[data["Origin Group"].eq("Canonical nitrogen"), "Trial Number"]
        if not nitrogen.empty:
            ax.axvline(nitrogen.min(), ls="--", color="0.35", lw=1)
        for _, row in highlights.iterrows():
            run = str(row["Run Name"])
            ax.scatter(row["Trial Number"], row[column], s=55,
                       color=highlight_colors[run], edgecolor="white", linewidth=.6, zorder=5,
                       label=run if ax is axes[0] else None)
        ax.set_ylabel(column.replace("Canonical ", ""))
        ax.grid(alpha=.2)
    axes[0].set_title("Best objective values attained through the tuning history (lower is better)")
    axes[-1].set_xlabel("Completed trial number")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), bbox_to_anchor=(.5, .98))
    fig.tight_layout(rect=(0, 0, 1, .91))
    return fig


def pooled_no3_rmse(components: pd.DataFrame) -> pd.DataFrame:
    """Calculate observation-count-weighted surface/bottom nitrate RMSE."""

    selected = components.loc[
        components["component"].isin(["surface_no3", "bottom_no3"])
        & components["status"].eq("calculated")
    ].copy()
    records: list[dict[str, Any]] = []
    for run_name, group in selected.groupby("Run Name"):
        by_component = group.drop_duplicates("component").set_index("component")
        if not {"surface_no3", "bottom_no3"}.issubset(by_component.index):
            continue
        ordered = by_component.loc[["surface_no3", "bottom_no3"]]
        counts = pd.to_numeric(ordered["observation_count"], errors="coerce").to_numpy(float)
        rmses = pd.to_numeric(ordered["rmse"], errors="coerce").to_numpy(float)
        if not np.isfinite(np.r_[counts, rmses]).all() or counts.sum() <= 0:
            continue
        records.append({
            "Run Name": str(run_name),
            "Pooled NO3 RMSE": float(np.sqrt(np.sum(counts * rmses**2) / counts.sum())),
        })
    return pd.DataFrame(records)


def plot_ph_no3_rmse_tradeoff(
    components: pd.DataFrame,
    *,
    highlight_runs: Sequence[str] = (),
    model_year: int | None = None,
    show_context: bool = False,
) -> plt.Figure:
    """Compare dimensional bottom-pH RMSE with pooled surface/bottom NO3 RMSE."""

    bottom = components.loc[
        components["component"].eq("bottom_ph") & components["status"].eq("calculated"),
        ["Run Name", "Model Year", "rmse"],
    ].drop_duplicates("Run Name", keep="last").rename(columns={"rmse": "Bottom pH RMSE"})
    data = bottom.merge(pooled_no3_rmse(components), on="Run Name", how="inner")
    if model_year is not None:
        data = data.loc[pd.to_numeric(data["Model Year"], errors="coerce").eq(int(model_year))]
    highlighted = data.loc[data["Run Name"].astype(str).isin(map(str, highlight_runs))]
    colors = run_color_map(highlight_runs)
    fig, ax = plt.subplots(figsize=(10, 7))
    if show_context:
        ax.scatter(data["Bottom pH RMSE"], data["Pooled NO3 RMSE"], s=34,
                   color="0.72", alpha=.48, label="Other evaluated runs")
    for _, row in highlighted.iterrows():
        run = str(row["Run Name"])
        ax.scatter(row["Bottom pH RMSE"], row["Pooled NO3 RMSE"], s=85,
                   color=colors[run], edgecolor="black", linewidth=.6, zorder=5, label=run)
    ax.set_xlabel("Bottom pH RMSE (NBS scale; lower is better)")
    ax.set_ylabel(r"Pooled surface/bottom $\mathrm{NO_3}$ RMSE (mmol m$^{-3}$; lower is better)")
    title = r"Bottom pH versus $\mathrm{NO_3}$ performance"
    ax.set_title(title + ("" if show_context else " for update cohort"))
    ax.grid(alpha=.2)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_pareto_by_origin(
    objectives: pd.DataFrame,
    *,
    highlight_runs: Sequence[str] = (),
) -> plt.Figure:
    """Show all valid objectives while emphasizing origin and the current front."""

    data = objectives.dropna(subset=list(OBJECTIVES)).copy()
    data["Pareto"] = pareto_mask(data)
    fig, ax = plt.subplots(figsize=(11, 8))
    for origin, group in data.groupby("Origin Group", sort=False):
        ax.scatter(group[OBJECTIVES[0]], group[OBJECTIVES[1]], s=32, alpha=.42,
                   color=ORIGIN_COLORS.get(origin, "0.5"), label=origin)
    front = data.loc[data["Pareto"]].sort_values(OBJECTIVES[0])
    ax.plot(front[OBJECTIVES[0]], front[OBJECTIVES[1]], color="0.15", lw=1.4,
            label="Current Pareto front", zorder=4)
    ax.scatter(front[OBJECTIVES[0]], front[OBJECTIVES[1]], s=75, facecolors="none",
               edgecolors="black", linewidths=1.3, zorder=5)
    highlights = data.loc[data["Run Name"].astype(str).isin(map(str, highlight_runs))]
    ax.scatter(highlights[OBJECTIVES[0]], highlights[OBJECTIVES[1]], marker="*", s=180,
               color="#F0E442", edgecolor="black", linewidth=.8, zorder=7, label="Update cohort")
    labels = pd.concat([data.loc[data["Origin Group"].eq("Dave")], highlights]).drop_duplicates("Run Name")
    for position, (_, row) in enumerate(labels.iterrows()):
        vertical_offset = (position % 3 - 1) * 8
        ax.annotate(str(row["Run Name"]), (row[OBJECTIVES[0]], row[OBJECTIVES[1]]),
                    xytext=(5, 5 + vertical_offset), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Canonical cost (lower is better)")
    ax.set_ylabel("Bottom pH objective (lower is better)")
    ax.set_title("Overall tuning tradeoff by run origin")
    ax.grid(alpha=.2)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_component_progress(
    components: pd.DataFrame,
    run_names: Sequence[str],
) -> plt.Figure:
    """Compare canonical weighted component contributions for a compact cohort."""

    selected = components.loc[
        components["Run Name"].astype(str).isin(map(str, run_names))
        & components["include_in_total"].fillna(False)
        & components["status"].eq("calculated")
    ].copy()
    table = selected.pivot(index="component", columns="Run Name", values="weighted_contribution")
    order = [name for name in run_names if name in table.columns]
    table = table.reindex(columns=order)
    fig, ax = plt.subplots(figsize=(max(9, 1.25 * len(order)), 8))
    image = ax.imshow(table.to_numpy(float), aspect="auto", cmap="magma_r")
    ax.set_xticks(np.arange(len(table.columns)), table.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(table.index)), [name.replace("_", " ") for name in table.index])
    for row in range(len(table.index)):
        for column in range(len(table.columns)):
            value = table.iat[row, column]
            if np.isfinite(value):
                ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if value > np.nanmedian(table.to_numpy(float)) else "black")
    fig.colorbar(image, ax=ax, label="Weighted contribution (lower is better)")
    ax.set_title("Progress in canonical cost components")
    fig.tight_layout()
    return fig


def plot_component_rmse_bars(
    components: pd.DataFrame,
    run_names: Sequence[str],
) -> plt.Figure:
    """Plot cohort RMSE by groups whose components share physical units."""

    groups = (
        ("pH", ("surface_ph", "bottom_ph"), "RMSE (NBS scale)"),
        ("Dissolved oxygen", ("surface_oxygen", "bottom_oxygen"), r"RMSE (mmol m$^{-3}$)"),
        (r"$\mathrm{NO_3}$", ("surface_no3", "bottom_no3"), r"RMSE (mmol m$^{-3}$)"),
        (r"$\mathrm{NH_4}$", ("surface_nh4", "bottom_nh4"), r"RMSE (mmol m$^{-3}$)"),
        ("Silica", ("surface_si", "bottom_si"), r"RMSE (mmol m$^{-3}$)"),
        ("Secchi depth", ("secchi_depth",), "RMSE (m)"),
        ("Sediment oxygen flux", ("sod",), "RMSE (flux units)"),
    )
    selected = components.loc[
        components["Run Name"].astype(str).isin(map(str, run_names))
        & components["status"].eq("calculated")
    ].copy()
    colors = run_color_map(run_names)
    fig, axes = plt.subplots(3, 3, figsize=(18, 13), squeeze=False)
    for ax, (title, component_names, ylabel) in zip(axes.ravel(), groups):
        subset = selected.loc[selected["component"].isin(component_names)]
        table = subset.pivot(index="component", columns="Run Name", values="rmse")
        table = table.reindex(index=list(component_names), columns=[r for r in run_names if r in table.columns])
        x = np.arange(len(table.index), dtype=float)
        width = .82 / max(1, len(table.columns))
        for position, run in enumerate(table.columns):
            offset = (position - (len(table.columns) - 1) / 2) * width
            ax.bar(x + offset, table[run], width=width, color=colors[str(run)], label=str(run))
        labels = [name.replace("surface_", "Surface ").replace("bottom_", "Bottom ")
                  .replace("secchi_depth", "Secchi depth").replace("sod", "SOD")
                  .replace("no3", "NO3").replace("nh4", "NH4").replace("si", "Si")
                  for name in table.index]
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.2)
    for ax in axes.ravel()[len(groups):]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), bbox_to_anchor=(.5, .97))
    fig.suptitle("Component RMSE for update cohort (panels use component-specific scales)", y=.995)
    fig.tight_layout(rect=(0, 0, 1, .91))
    return fig


def resolve_cost_file(archive: pd.DataFrame, run_name: str, cost_root: Path) -> Path:
    """Resolve one run's maintained cost-summary NetCDF."""

    row = archive.loc[archive["Run Name"].astype(str).eq(str(run_name))]
    if row.empty:
        raise KeyError(f"Run {run_name!r} is absent from the canonical archive")
    value = Path(str(row.iloc[-1]["Cost File"]))
    path = value if value.is_absolute() else cost_root / value
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _dates(dataset: Any, coordinate: str, year: int) -> pd.DatetimeIndex:
    values = dataset[coordinate].values
    if np.issubdtype(values.dtype, np.datetime64):
        return pd.to_datetime(values)
    return pd.Timestamp(year=year, month=1, day=1) + pd.to_timedelta(values.astype(int) - 1, unit="D")


def _paired(dataset: Any, observation: str, model: str, selectors: Mapping[str, str], year: int):
    observed = dataset[observation].sel(**selectors)
    modeled = dataset[model].sel(**selectors)
    coordinate = "Day" if "Day" in observed.dims else "Date"
    valid = np.isfinite(observed.values) & np.isfinite(modeled.values)
    return _dates(dataset, coordinate, year)[valid], observed.values[valid], modeled.values[valid]


def _plot_with_gaps(
    ax: plt.Axes,
    dates: Sequence[Any],
    values: Sequence[float],
    *,
    color: str,
    label: str,
    maximum_gap_days: int,
    marker: str | None = None,
) -> None:
    """Plot sampled values without drawing through long observation gaps."""

    dates_array = pd.to_datetime(np.asarray(dates))
    values_array = np.asarray(values, dtype=float)
    if len(dates_array) == 0:
        return
    order = np.argsort(dates_array)
    dates_array, values_array = dates_array[order], values_array[order]
    differences = np.diff(dates_array.to_numpy()).astype("timedelta64[D]").astype(int)
    breaks = np.flatnonzero(differences > int(maximum_gap_days)) + 1
    for position, (date_piece, value_piece) in enumerate(
        zip(np.split(dates_array.to_numpy(), breaks), np.split(values_array, breaks))
    ):
        ax.plot(
            date_piece, value_piece, lw=1.15, color=color, alpha=.9,
            marker=marker, ms=3 if marker else None,
            label=label if position == 0 else None,
        )


def plot_station_time_series(
    archive: pd.DataFrame,
    run_names: Sequence[str],
    *,
    cost_root: Path,
    variable: str,
    stations: Sequence[str],
    year: int = 2005,
) -> plt.Figure:
    """Plot surface/bottom pH or oxygen observations against selected runs."""

    import xarray as xr

    specs = {
        "pH": ("pH_obs", "pH_mod", "pH (NBS scale)"),
        "oxygen": ("oxygen_obs", "oxygen_mod", r"Dissolved oxygen (mmol m$^{-3}$)"),
    }
    if variable not in specs:
        raise ValueError(f"Station time series supports {sorted(specs)}")
    observation, model, ylabel = specs[variable]
    datasets = {
        run: xr.open_dataset(resolve_cost_file(archive, run, cost_root))
        for run in run_names
    }
    colors = run_color_map(run_names)
    try:
        fig, axes = plt.subplots(len(stations), 2, figsize=(14, 3.1 * len(stations)),
                                 sharex=True, squeeze=False)
        for row, station in enumerate(stations):
            for column, depth in enumerate(("Surface", "Bottom")):
                ax = axes[row, column]
                observations_plotted = False
                for index, (run, dataset) in enumerate(datasets.items()):
                    dates, observed, modeled = _paired(
                        dataset, observation, model, {"Site": station, "Depth": depth}, year
                    )
                    if not observations_plotted:
                        ax.scatter(dates, observed, s=10, color="black", alpha=.58,
                                   label="Observations", zorder=5)
                        observations_plotted = True
                    _plot_with_gaps(
                        ax, dates, modeled, color=colors[str(run)],
                        label=run, maximum_gap_days=14,
                    )
                ax.set_title(f"{station} — {depth}")
                ax.grid(alpha=.18)
                ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
                if column == 0:
                    ax.set_ylabel(ylabel)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.suptitle(f"Observed and modeled {ylabel.split(' (')[0]} — {year}", y=.995)
        fig.legend(handles, labels, loc="upper center", ncol=min(5, len(labels)), bbox_to_anchor=(.5, .965))
        fig.tight_layout(rect=(0, 0, 1, .91))
        return fig
    finally:
        for dataset in datasets.values():
            dataset.close()


def plot_no3_time_series(
    archive: pd.DataFrame,
    run_names: Sequence[str],
    *,
    cost_root: Path,
    year: int = 2005,
) -> plt.Figure:
    """Plot surface and bottom nitrate observations against selected runs."""

    import xarray as xr

    datasets = {
        run: xr.open_dataset(resolve_cost_file(archive, run, cost_root))
        for run in run_names
    }
    colors = run_color_map(run_names)
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharex=True, sharey=True)
        for ax, depth in zip(axes, ("Surface", "Bottom")):
            observations_plotted = False
            for index, (run, dataset) in enumerate(datasets.items()):
                dates, observed, modeled = _paired(
                    dataset, "NO3_obs", "NO3_mod", {"Depth": depth}, year
                )
                if not observations_plotted:
                    ax.scatter(dates, observed, s=28, color="black", alpha=.75,
                               label="Observations", zorder=5)
                    observations_plotted = True
                _plot_with_gaps(
                    ax, dates, modeled, color=colors[str(run)],
                    label=run, maximum_gap_days=60, marker=".",
                )
            ax.set_title(depth)
            ax.grid(alpha=.18)
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        axes[0].set_ylabel(r"$\mathrm{NO_3}$ (mmol m$^{-3}$)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.suptitle(f"Observed and modeled nitrate — {year}", y=.99)
        fig.legend(handles, labels, loc="upper center", ncol=min(5, len(labels)), bbox_to_anchor=(.5, .91))
        fig.tight_layout(rect=(0, 0, 1, .82))
        return fig
    finally:
        for dataset in datasets.values():
            dataset.close()


def resolve_station_file(run_name: str, cost_root: Path, *, year: int) -> Path:
    """Resolve a station-output file without duplicating a year suffix."""

    run = str(run_name)
    base = run[:-5] if run.endswith(f"_{int(year)}") else run
    candidates = (
        Path(cost_root) / f"ocean_sta_{run}.nc",
        Path(cost_root) / f"ocean_sta_{base}_{int(year)}.nc",
    )
    for candidate in dict.fromkeys(candidates):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("No station output found; tried: " + ", ".join(map(str, candidates)))


def continuation_cost_files(
    run_names: Sequence[str], cost_root: Path, *, target_year: int = 2006
) -> dict[str, Path]:
    """Return available continuation summaries keyed by the cohort run name."""

    files: dict[str, Path] = {}
    for run_name in run_names:
        run = str(run_name)
        base = run[:-5] if run.endswith("_2005") else run
        candidate = Path(cost_root) / f"{base}_{int(target_year)}.nc"
        if candidate.is_file():
            files[run] = candidate
    return files


def load_station_coordinates(
    station_file: Path,
    station_definition_root: Path,
    aliases: Mapping[str, str],
) -> pd.DataFrame:
    """Load authoritative station coordinates and expose report-facing labels."""

    import xarray as xr

    from .independent_validation_core import load_model_stations, station_definition_path

    with xr.open_dataset(station_file, decode_times=False) as dataset:
        definition = station_definition_path(dataset, station_definition_root)
        stations = load_model_stations(dataset, definition)
    missing = [name for name in aliases.values() if name not in stations]
    if missing:
        raise KeyError(f"Station definition is missing requested stations: {missing}")
    return pd.DataFrame([
        {
            "Station": label,
            "Model Station": model_name,
            "Longitude": stations[model_name].longitude,
            "Latitude": stations[model_name].latitude,
        }
        for label, model_name in aliases.items()
    ])


def load_map_grid(station_file: Path, grid_root: Path) -> dict[str, np.ndarray]:
    """Load the ROMS grid named by a station file for map context."""

    import xarray as xr

    with xr.open_dataset(station_file, decode_times=False) as station_dataset:
        if "grd_file" not in station_dataset.attrs:
            raise KeyError(f"{station_file} does not record grd_file")
        grid_file = Path(grid_root) / Path(station_dataset.attrs["grd_file"]).name
    if not grid_file.is_file():
        raise FileNotFoundError(grid_file)
    with xr.open_dataset(grid_file, decode_times=False) as grid:
        return {
            "longitude": np.asarray(grid["lon_rho"].values),
            "latitude": np.asarray(grid["lat_rho"].values),
            "mask": np.asarray(grid["mask_rho"].values),
        }


def station_rmse_table(
    cost_files: Mapping[str, Path],
    *,
    observation: str,
    model: str,
    station_dimension: str,
    depth: str,
) -> pd.DataFrame:
    """Calculate station-level absolute RMSE from jointly finite pairs."""

    import xarray as xr

    rows: list[dict[str, Any]] = []
    for run_name, path in cost_files.items():
        with xr.open_dataset(path) as dataset:
            observed = dataset[observation]
            modeled = dataset[model]
            if "Depth" in observed.dims:
                observed = observed.sel(Depth=depth)
                modeled = modeled.sel(Depth=depth)
            for station in dataset[station_dimension].values:
                obs = np.asarray(observed.sel({station_dimension: station}).values, dtype=float)
                mod = np.asarray(modeled.sel({station_dimension: station}).values, dtype=float)
                valid = np.isfinite(obs) & np.isfinite(mod)
                rows.append({
                    "Run Name": str(run_name),
                    "Station": str(station),
                    "RMSE": float(np.sqrt(np.mean((mod[valid] - obs[valid]) ** 2)))
                    if valid.any() else np.nan,
                    "Paired Count": int(valid.sum()),
                })
    return pd.DataFrame(rows)


def _draw_grid_context(ax: plt.Axes, grid: Mapping[str, np.ndarray], extent: Sequence[float]) -> None:
    longitude = np.asarray(grid["longitude"])
    latitude = np.asarray(grid["latitude"])
    mask = np.asarray(grid["mask"])
    ax.pcolormesh(longitude, latitude, np.where(mask > .5, 1.0, np.nan),
                  cmap="Blues", vmin=0, vmax=4, alpha=.22, shading="auto", rasterized=True)
    ax.contour(longitude, latitude, mask, levels=[.5], colors="0.38", linewidths=.55)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    middle_latitude = (extent[2] + extent[3]) / 2
    ax.set_aspect(1 / np.cos(np.deg2rad(middle_latitude)))


def plot_station_rmse_atlas(
    metrics: pd.DataFrame,
    coordinates: pd.DataFrame,
    run_names: Sequence[str],
    *,
    grid: Mapping[str, np.ndarray],
    title: str,
    colorbar_label: str,
    group_labels: Mapping[str, str] | None = None,
    columns: int = 5,
) -> plt.Figure:
    """Map absolute station RMSE for every available run on a shared scale."""

    order = [str(run) for run in run_names if str(run) in set(metrics["Run Name"])]
    rows = int(np.ceil(len(order) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.45 * columns, 4.0 * rows), squeeze=False)
    data = metrics.merge(coordinates, on="Station", how="left", validate="many_to_one")
    finite = pd.to_numeric(data["RMSE"], errors="coerce").to_numpy(float)
    finite = finite[np.isfinite(finite)]
    vmax = float(finite.max()) if finite.size else 1.0
    vmax = vmax if vmax > 0 else 1.0
    max_count = max(1, int(pd.to_numeric(data["Paired Count"], errors="coerce").max()))
    margin = .035
    extent = (
        float(coordinates["Longitude"].min()) - margin,
        float(coordinates["Longitude"].max()) + margin,
        float(coordinates["Latitude"].min()) - margin,
        float(coordinates["Latitude"].max()) + margin,
    )
    image = None
    for position, run in enumerate(order):
        ax = axes.ravel()[position]
        _draw_grid_context(ax, grid, extent)
        subset = data.loc[data["Run Name"].eq(run)]
        sizes = 24 + 76 * subset["Paired Count"].to_numpy(float) / max_count
        image = ax.scatter(
            subset["Longitude"], subset["Latitude"], c=subset["RMSE"], s=sizes,
            cmap="viridis", vmin=0, vmax=vmax, edgecolor="black", linewidth=.45, zorder=4,
        )
        for _, station in subset.iterrows():
            ax.annotate(str(station["Station"]), (station["Longitude"], station["Latitude"]),
                        xytext=(3, 2), textcoords="offset points", fontsize=6, zorder=5)
        subtitle = (group_labels or {}).get(run)
        ax.set_title(run + (f"\n{subtitle}" if subtitle else ""), fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(order):]:
        ax.set_visible(False)
    if image is not None:
        colorbar_axis = fig.add_axes((.915, .18, .016, .64))
        fig.colorbar(image, cax=colorbar_axis, label=colorbar_label)
    fig.suptitle(title, y=.995)
    fig.text(.5, .005, "Marker area indicates paired-observation count; all available stations are shown.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.045, right=.89, bottom=.04, top=.93, wspace=.18, hspace=.28)
    return fig


def monthly_rmse_tables(
    cost_files: Mapping[str, Path],
    specifications: Mapping[str, Mapping[str, str]],
) -> dict[str, dict[str, pd.DataFrame]]:
    """Calculate pooled monthly RMSE and pair counts for several diagnostics."""

    import xarray as xr

    runs = list(map(str, cost_files))
    result = {
        key: {
            "rmse": pd.DataFrame(np.nan, index=runs, columns=range(1, 13)),
            "count": pd.DataFrame(0, index=runs, columns=range(1, 13), dtype=int),
        }
        for key in specifications
    }
    for run_name, path in cost_files.items():
        with xr.open_dataset(path) as dataset:
            dataset_year = int(dataset.attrs.get("year", specifications[next(iter(specifications))].get("year", 2005)))
            for key, specification in specifications.items():
                observed = dataset[specification["observation"]]
                modeled = dataset[specification["model"]]
                depth = specification.get("depth")
                if depth and "Depth" in observed.dims:
                    observed = observed.sel(Depth=depth)
                    modeled = modeled.sel(Depth=depth)
                coordinate = specification.get("coordinate")
                if not coordinate:
                    coordinate = next(dim for dim in observed.dims if dim in {"Day", "Date", "DateSi", "DateCHRP"})
                dates = _dates(dataset, coordinate, dataset_year)
                for month in range(1, 13):
                    positions = np.flatnonzero(dates.month == month)
                    if not len(positions):
                        continue
                    obs = np.asarray(observed.isel({coordinate: positions}).values, dtype=float)
                    mod = np.asarray(modeled.isel({coordinate: positions}).values, dtype=float)
                    valid = np.isfinite(obs) & np.isfinite(mod)
                    count = int(valid.sum())
                    result[key]["count"].at[str(run_name), month] = count
                    if count:
                        result[key]["rmse"].at[str(run_name), month] = float(
                            np.sqrt(np.mean((mod[valid] - obs[valid]) ** 2))
                        )
    return result


def plot_monthly_rmse_heatmaps(
    monthly: Mapping[str, Mapping[str, pd.DataFrame]],
    run_names: Sequence[str],
    *,
    panel_titles: Mapping[str, str],
    title: str,
    units: Mapping[str, str],
    columns: int = 2,
) -> plt.Figure:
    """Plot run-by-month absolute RMSE with a paired-count strip per panel."""

    keys = list(panel_titles)
    rows = int(np.ceil(len(keys) / columns))
    panel_height = max(3.9, .32 * len(run_names) + 1.6)
    panel_width = 6.4 if columns >= 3 else 8.2
    fig = plt.figure(figsize=(panel_width * columns, panel_height * rows))
    outer = fig.add_gridspec(rows, columns, hspace=.38, wspace=.22)
    month_labels = list("JFMAMJJASOND")
    for position, key in enumerate(keys):
        cell = outer[position // columns, position % columns].subgridspec(2, 1, height_ratios=(12, .7), hspace=.05)
        ax = fig.add_subplot(cell[0])
        count_ax = fig.add_subplot(cell[1], sharex=ax)
        rmse = monthly[key]["rmse"].reindex([str(run) for run in run_names])
        counts = monthly[key]["count"].reindex([str(run) for run in run_names]).fillna(0)
        values = np.ma.masked_invalid(rmse.to_numpy(float))
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("0.86")
        image = ax.imshow(values, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0)
        ax.set_yticks(np.arange(len(rmse.index)), rmse.index, fontsize=8)
        ax.tick_params(axis="x", labelbottom=False)
        ax.set_title(panel_titles[key])
        fig.colorbar(image, ax=ax, pad=.012, fraction=.035, label=units[key])
        representative_counts = counts.median(axis=0).to_numpy(float)[None, :]
        count_image = count_ax.imshow(representative_counts, aspect="auto", cmap="Greys", interpolation="nearest")
        count_ax.set_yticks([0], ["paired n"], fontsize=7)
        count_ax.set_xticks(np.arange(12), month_labels, fontsize=8)
        for month, value in enumerate(representative_counts.ravel()):
            count_ax.text(month, 0, f"{int(value)}", ha="center", va="center", fontsize=6,
                          color="white" if value > np.nanmax(representative_counts) * .55 else "black")
        count_ax.tick_params(length=0)
        count_ax.spines[:].set_visible(False)
    for position in range(len(keys), rows * columns):
        ax = fig.add_subplot(outer[position // columns, position % columns])
        ax.set_visible(False)
    fig.suptitle(title, y=.985)
    fig.text(.5, .01, "Gray RMSE cells have no paired observations; coverage strips show the median paired count across runs.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.11, right=.96, bottom=.085, top=.88)
    return fig


def discover_station_run_files(run_name: str, cost_root: Path) -> dict[int, Path]:
    """Discover annual station files for one run family in chronological order."""

    pattern = re.compile(rf"^ocean_sta_{re.escape(str(run_name))}_(20\d{{2}})\.nc$")
    files: dict[int, Path] = {}
    for path in Path(cost_root).glob(f"ocean_sta_{run_name}_20??.nc"):
        match = pattern.match(path.name)
        if match:
            files[int(match.group(1))] = path
    return dict(sorted(files.items()))


def _focus_station_layers(
    dataset: Any,
    *,
    station_index: int,
) -> Any:
    """Select surface/bottom layers and calculate NBS pH as in cost_function_v2."""

    import gsw
    import PyCO2SYS as pyco2
    import xarray as xr

    required = {
        "temp", "salt", "oxygen", "chlorophyll1", "chlorophyll2",
        "TIC", "alkalinity",
        "h", "Cs_r", "lat_rho", "lon_rho",
    }
    missing = required - set(dataset.variables)
    if missing:
        raise KeyError(f"Station file is missing focus variables: {sorted(missing)}")
    selected = dataset[
        ["temp", "salt", "oxygen", "chlorophyll1", "chlorophyll2",
         "TIC", "alkalinity",
         "h", "Cs_r", "lat_rho", "lon_rho"]
    ].isel(station=station_index, s_rho=[-1, 0]).load()
    selected = selected.assign_coords(s_rho=["Surface", "Bottom"]).rename(s_rho="Depth")
    selected["salt"] = selected["salt"].where(selected["salt"] >= 0)

    z = selected["Cs_r"] * selected["h"]
    pressure = xr.apply_ufunc(gsw.p_from_z, z, selected["lat_rho"])
    pressure = xr.broadcast(pressure, selected["temp"])[0].transpose(*selected["temp"].dims)
    longitude = xr.broadcast(selected["lon_rho"], selected["temp"])[0].transpose(
        *selected["temp"].dims
    )
    latitude = xr.broadcast(selected["lat_rho"], selected["temp"])[0].transpose(
        *selected["temp"].dims
    )
    absolute_salinity = xr.apply_ufunc(
        gsw.SA_from_SP, selected["salt"], pressure, longitude, latitude
    )
    conservative_temperature = xr.apply_ufunc(
        gsw.CT_from_pt, absolute_salinity, selected["temp"]
    )
    density = xr.apply_ufunc(
        gsw.rho, absolute_salinity, conservative_temperature, pressure
    )
    insitu_temperature = xr.apply_ufunc(
        gsw.t_from_CT, absolute_salinity, conservative_temperature, pressure
    )
    tic_umol_kg = selected["TIC"] * 1000 / density
    alkalinity_umol_kg = selected["alkalinity"] * 1000 / density
    valid = (
        np.isfinite(tic_umol_kg)
        & np.isfinite(alkalinity_umol_kg)
        & np.isfinite(insitu_temperature)
        & np.isfinite(absolute_salinity)
        & np.isfinite(pressure)
        & (tic_umol_kg > 0)
        & (alkalinity_umol_kg > 0)
    )
    carbonate = pyco2.sys(
        par1=alkalinity_umol_kg.where(valid).values,
        par1_type=1,
        par2=tic_umol_kg.where(valid).values,
        par2_type=2,
        temperature=insitu_temperature.where(valid).values,
        salinity=selected["salt"].where(valid).values,
        pressure=pressure.where(valid).values,
    )
    return selected.assign(
        ph=(selected["temp"].dims, carbonate["pH_nbs"]),
    )


def load_focus_station_daily_model(
    run_name: str,
    *,
    cost_root: Path,
    station_definition_root: Path,
    station_name: str,
    timezone: str = "America/New_York",
) -> tuple[pd.DataFrame, dict[int, Path]]:
    """Calculate complete local-day surface/bottom means from a run family."""

    import xarray as xr

    from .independent_validation_core import (
        _expected_local_records,
        _utc_time_index,
        load_model_stations,
        station_definition_path,
    )

    files = discover_station_run_files(run_name, cost_root)
    if not files:
        raise FileNotFoundError(f"No annual station files found for {run_name!r}")
    pieces: list[pd.DataFrame] = []
    for year, path in files.items():
        with xr.open_dataset(path) as dataset:
            definition = station_definition_path(dataset, station_definition_root)
            stations = load_model_stations(dataset, definition)
            if station_name not in stations:
                raise KeyError(f"{station_name!r} is absent from {definition}")
            selected = _focus_station_layers(
                dataset, station_index=stations[station_name].index
            )
            times = _utc_time_index(dataset)
        for depth in ("Surface", "Bottom"):
            layer = selected.sel(Depth=depth)
            pieces.append(pd.DataFrame({
                "time_utc": times,
                "Depth": depth,
                "temperature": np.asarray(layer["temp"].values, dtype=float),
                "salinity": np.asarray(layer["salt"].values, dtype=float),
                "oxygen": np.asarray(layer["oxygen"].values, dtype=float),
                "ph": np.asarray(layer["ph"].values, dtype=float),
                "chlorophyll": np.asarray(
                    layer["chlorophyll1"].values + layer["chlorophyll2"].values,
                    dtype=float,
                ),
            }))
    half_hourly = pd.concat(pieces, ignore_index=True)
    half_hourly = half_hourly.drop_duplicates(["Depth", "time_utc"], keep="first")
    half_hourly["time_local"] = half_hourly["time_utc"].dt.tz_convert(timezone)
    half_hourly["Date"] = half_hourly["time_local"].dt.tz_localize(None).dt.normalize()
    grouped = half_hourly.groupby(["Depth", "Date"], sort=True)
    daily = grouped[list(FOCUS_VARIABLES)].mean()
    finite_counts = grouped[list(FOCUS_VARIABLES)].count()
    daily["record_count"] = grouped.size()
    daily = daily.reset_index()
    finite_counts = finite_counts.reset_index()
    daily["expected_record_count"] = daily["Date"].map(
        lambda value: _expected_local_records(value, timezone)
    )
    complete_time = daily["record_count"].eq(daily["expected_record_count"])
    for variable in FOCUS_VARIABLES:
        complete_variable = finite_counts[variable].eq(daily["expected_record_count"])
        daily.loc[~(complete_time & complete_variable), variable] = np.nan
    daily["complete_local_day"] = complete_time
    daily["Run Name"] = str(run_name)
    daily["Station"] = station_name
    daily = daily.loc[daily["complete_local_day"]].copy()
    return daily.sort_values(["Date", "Depth"]).reset_index(drop=True), files


def load_focus_station_observations(
    run_name: str,
    years: Sequence[int],
    *,
    cost_root: Path,
    site: str,
) -> pd.DataFrame:
    """Load daily NBFSMN observations from maintained annual cost summaries."""

    import xarray as xr

    variable_names = {
        "temperature": "temp_obs",
        "salinity": "salt_obs",
        "oxygen": "oxygen_obs",
        "ph": "pH_obs",
    }
    pieces: list[pd.DataFrame] = []
    for year in years:
        path = Path(cost_root) / f"{run_name}_{int(year)}.nc"
        if not path.is_file():
            continue
        with xr.open_dataset(path) as dataset:
            dates = _dates(dataset, "Day", int(year))
            for depth in ("Surface", "Bottom"):
                frame = pd.DataFrame({"Date": dates, "Depth": depth})
                for key, variable in variable_names.items():
                    frame[key] = np.asarray(
                        dataset[variable].sel(Site=site, Depth=depth).values,
                        dtype=float,
                    )
                pieces.append(frame)
    if not pieces:
        return pd.DataFrame(columns=["Date", "Depth", *variable_names])
    return pd.concat(pieces, ignore_index=True).sort_values(["Date", "Depth"])


def load_focus_chlorophyll_observations(
    path: Path,
    years: Sequence[int],
    *,
    site: str,
) -> pd.DataFrame:
    """Load surface daily chlorophyll observations for one NBFSMN site."""

    from .independent_validation_core import prepare_chlorophyll_observations

    observations = prepare_chlorophyll_observations(path, years)
    observations = observations.loc[observations["site"].astype(str).eq(str(site))].copy()
    return (
        observations.rename(columns={"date": "Date", "observation_value": "chlorophyll"})
        .assign(Depth="Surface")[["Date", "Depth", "chlorophyll"]]
        .sort_values("Date")
        .reset_index(drop=True)
    )


def monthly_means_from_daily(daily: pd.DataFrame) -> pd.DataFrame:
    """Average daily values with equal weight per finite local calendar day."""

    if daily.empty:
        return daily.copy()
    data = daily.copy()
    data["Month"] = pd.to_datetime(data["Date"]).dt.to_period("M").dt.to_timestamp()
    variables = [name for name in FOCUS_VARIABLES if name in data]
    means = data.groupby(["Depth", "Month"], as_index=False)[variables].mean()
    counts = data.groupby(["Depth", "Month"], as_index=False)[variables].count()
    counts = counts.rename(columns={name: f"{name}_day_count" for name in variables})
    return means.merge(counts, on=["Depth", "Month"], validate="one_to_one")


def plot_focus_station_timeseries(
    model: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    run_name: str,
    station_label: str,
    frequency: str,
) -> plt.Figure:
    """Plot one run's surface/bottom physical, oxygen, pH, and chlorophyll series."""

    if frequency not in {"daily", "monthly"}:
        raise ValueError("frequency must be 'daily' or 'monthly'")
    date_column = "Date" if frequency == "daily" else "Month"
    fig, axes = plt.subplots(
        len(FOCUS_VARIABLES), 2,
        figsize=(16, 3.0 * len(FOCUS_VARIABLES)),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    for row, variable in enumerate(FOCUS_VARIABLES):
        for column, depth in enumerate(("Surface", "Bottom")):
            ax = axes[row, column]
            model_layer = model.loc[model["Depth"].eq(depth)]
            observation_layer = observations.loc[observations["Depth"].eq(depth)]
            if frequency == "daily":
                _plot_with_gaps(
                    ax,
                    model_layer[date_column],
                    model_layer[variable],
                    color="#0072B2",
                    label=f"{run_name} daily mean",
                    maximum_gap_days=2,
                )
            else:
                _plot_with_gaps(
                    ax,
                    model_layer[date_column],
                    model_layer[variable],
                    color="#0072B2",
                    label=f"{run_name} monthly mean",
                    maximum_gap_days=45,
                    marker="o",
                )
            valid = (
                observation_layer[variable].notna()
                if variable in observation_layer else pd.Series(False, index=observation_layer.index)
            )
            if valid.any():
                ax.scatter(
                    observation_layer.loc[valid, date_column],
                    observation_layer.loc[valid, variable],
                    s=14 if frequency == "daily" else 28,
                    marker="s",
                    color="black",
                    alpha=.62,
                    zorder=5,
                    label="Greenwich Bay observations",
                )
            else:
                ax.text(
                    .02, .93, "No colocated observations available",
                    transform=ax.transAxes, ha="left", va="top", fontsize=8, color="0.35",
                )
            if row == 0:
                ax.set_title(depth)
            ax.set_ylabel(
                f"{FOCUS_VARIABLE_LABELS[variable]}\n({FOCUS_VARIABLE_UNITS[variable]})"
            )
            ax.grid(alpha=.2)
            ax.xaxis.set_major_locator(mdates.YearLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(.5, .965))
    years = pd.to_datetime(model[date_column]).dt.year
    year_range = f"{int(years.min())}–{int(years.max())}"
    fig.suptitle(
        f"{run_name} at {station_label}: {frequency} surface and bottom time series ({year_range})",
        y=.995,
    )
    fig.tight_layout(rect=(0, .015, 1, .93))
    return fig


def save_figure(fig: plt.Figure, output: Path, *, enabled: bool, dpi: int = 300) -> None:
    """Save only when explicitly enabled; otherwise leave external state untouched."""

    if not enabled:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
