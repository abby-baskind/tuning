"""Interpretive plots for the canonical MO-BIO notebook.

The functions in this module are deliberately side-effect light: they read
the supplied tables (and, for station diagnostics, cost-summary NetCDFs),
return any derived diagnostic tables, and save figures only when requested.
They never modify an Optuna study or a run inventory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from . import canonical_mo_bio as cmo


UPPER_BAY_STATIONS = {"PD", "BR", "CP"}
OPTIMIZER_FAMILY_COLORS = {
    "Chlorophyll bridge experiment": "#8C6D31",
    "Canonical CBN TPE": "#1B9E77",
    "Canonical nitrate-guarded TPE": "#00796B",
    "Canonical nitrogen TPE": "#CC79A7",
    "Canonical v2 TPE": "#6F4EAF",
    "Canonical TPE": "#009E73",
    "MO-BIO TPE": "#E69F00",
    "GP": "#D55E00",
    "Legacy TPE": "#0072B2",
    "LHS": "#56B4E9",
    "Historical/manual": "#999999",
    "Unknown": "#999999",
}

FIGURE_LABELS = {
    "Canonical Cost": "Cost",
    "Canonical Bottom pH Objective": "Bottom pH nRMSE",
    "Canonical CBN TPE": "CBN TPE",
    "Canonical nitrate-guarded TPE": "Nitrate-guarded TPE",
    "Canonical nitrogen TPE": "Nitrogen TPE",
    "Canonical v2 TPE": "v2 TPE",
    "Canonical TPE": "TPE",
}


def figure_label(value: Any) -> str:
    """Return a concise, audience-facing label without changing stored names."""

    return FIGURE_LABELS.get(str(value), str(value))


COMPONENT_UNITS = {
    "surface_ph": "pH units",
    "bottom_ph": "pH units",
    "surface_oxygen": "mmol m⁻³",
    "bottom_oxygen": "mmol m⁻³",
    "surface_no3": "mmol N m⁻³",
    "bottom_no3": "mmol N m⁻³",
    "surface_nh4": "mmol N m⁻³",
    "bottom_nh4": "mmol N m⁻³",
    "surface_si": "mmol Si m⁻³",
    "bottom_si": "mmol Si m⁻³",
    "secchi_depth": "m",
    "sod": "flux units",
}

CHLOROPHYLL_EXPERIMENT_RUNS = (
    "O66X_REPRO",
    "O66X_CHL_CURRENT",
    "O66X_CHL_REVERSE",
    "O66X_CHL_LOW",
    "O66X_CHL_LOW12",
    "O66X_CHL_LOW21",
)


def _finish(fig, output: Path | None, *, dpi: int = 220) -> None:
    fig.tight_layout()
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def _trial_optimizer_family(trial: Any) -> str:
    run_name = trial.user_attrs.get(
        "Actual Run Name", trial.user_attrs.get("Run Name", "")
    )
    inferred = cmo.optimizer_family(run_name)
    if inferred == "Chlorophyll bridge experiment":
        return inferred
    return str(trial.user_attrs.get("Evidence Origin") or inferred)


def _heatmap(
    ax,
    values: pd.DataFrame,
    *,
    title: str,
    colorbar_label: str,
    cmap: str = "viridis",
    fmt: str | None = None,
    annotation_values: pd.DataFrame | None = None,
) -> None:
    matrix = values.to_numpy(dtype=float)
    image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap)
    ax.set_xticks(np.arange(values.shape[1]), values.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(values.shape[0]), values.index)
    ax.set_title(title)
    colorbar = ax.figure.colorbar(image, ax=ax, shrink=0.82)
    colorbar.set_label(colorbar_label)
    if fmt and matrix.size <= 300:
        annotations = annotation_values.to_numpy(dtype=float) if annotation_values is not None else matrix
        for row, column in np.argwhere(np.isfinite(matrix)):
            ax.text(column, row, format(annotations[row, column], fmt), ha="center", va="center", fontsize=7)


def top_run_metric_tables(
    archive: pd.DataFrame,
    components: pd.DataFrame,
    *,
    study: Any | None = None,
    run_name_prefix: str = "CBN_",
    near_pareto_count: int = 5,
    recent_count: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return selected-run overview plus dimensional and normalized RMSE tables.

    The selection contains every feasible exact-front run, the strongest rows
    from the first near-Pareto layer (internal rank 1), and the most recently
    completed native trials. Duplicate runs are retained only once.
    """

    required = {"Run Name", "Pareto Rank", *cmo.OBJECTIVE_COLUMNS}
    missing = sorted(required.difference(archive.columns))
    if missing:
        raise ValueError(f"Archive is missing top-run columns: {missing}")
    frame = archive.copy()
    feasible = (
        frame[cmo.GUARDRAIL_FEASIBLE_ATTR].fillna(False).eq(True)
        if cmo.GUARDRAIL_FEASIBLE_ATTR in frame
        else pd.Series(True, index=frame.index)
    )
    rank = pd.to_numeric(frame["Pareto Rank"], errors="coerce")
    exact = frame.loc[feasible & rank.eq(0)].sort_values(
        [cmo.OBJECTIVE_COLUMNS[0], cmo.OBJECTIVE_COLUMNS[1]]
    )
    near = frame.loc[feasible & rank.eq(1)].copy()
    near_sort = [
        column for column in ["Normalized Ideal Distance", *cmo.OBJECTIVE_COLUMNS]
        if column in near
    ]
    near = near.sort_values(near_sort).head(int(near_pareto_count))

    reasons: dict[str, list[str]] = {}
    ordered_names: list[str] = []
    for label, rows in (("Exact Pareto front", exact), ("First near-Pareto front", near)):
        for name in rows["Run Name"].astype(str):
            reasons.setdefault(name, []).append(label)
            if name not in ordered_names:
                ordered_names.append(name)

    if study is not None:
        recent_trials = [
            trial for trial in study.trials
            if trial.state.name == "COMPLETE"
            and str(trial.user_attrs.get("Run Name", "")).startswith(run_name_prefix)
        ]
        recent_trials.sort(
            key=lambda trial: (
                trial.datetime_complete or trial.datetime_start,
                trial.number,
            ),
            reverse=True,
        )
        for trial in recent_trials[: int(recent_count)]:
            name = str(trial.user_attrs.get("Run Name"))
            reasons.setdefault(name, []).append("Recent CBN trial")
            if name not in ordered_names:
                ordered_names.append(name)

    selected = frame.loc[frame["Run Name"].astype(str).isin(ordered_names)].copy()
    selected["Selection"] = selected["Run Name"].astype(str).map(
        lambda name: "; ".join(reasons.get(name, []))
    )
    order = {name: index for index, name in enumerate(ordered_names)}
    selected["_order"] = selected["Run Name"].astype(str).map(order)
    overview_columns = [
        column for column in [
            "Run Name", "Selection", "Pareto Rank", *cmo.OBJECTIVE_COLUMNS,
            cmo.GUARDRAIL_FEASIBLE_ATTR, cmo.GUARDRAIL_VIOLATIONS_ATTR,
            "Evidence Origin",
        ] if column in selected
    ]
    overview = selected.sort_values("_order")[overview_columns].reset_index(drop=True)

    metric_rows = components.loc[
        components["Run Name"].astype(str).isin(ordered_names)
        & components["include_in_total"].eq(True)
        & components["status"].eq("calculated")
    ].copy()
    metric_rows["Target"] = metric_rows.apply(
        lambda row: (
            f"{row.get('label', row['component'])} "
            f"[{COMPONENT_UNITS.get(str(row['component']), 'native units')}]"
        ),
        axis=1,
    )
    dimensional = metric_rows.pivot_table(
        index="Run Name", columns="Target", values="rmse", aggfunc="last"
    ).reindex(ordered_names)
    normalized = metric_rows.pivot_table(
        index="Run Name", columns="Target", values="normalized_rmse", aggfunc="last"
    ).reindex(ordered_names)
    return overview, dimensional, normalized


def plot_top_run_dimensional_rmse(
    dimensional_rmse: pd.DataFrame,
    *,
    output: Path | None = None,
) -> None:
    """Plot unit-aware RMSE values with within-variable relative coloring."""

    if dimensional_rmse.empty:
        return
    low = dimensional_rmse.min(axis=0)
    span = dimensional_rmse.max(axis=0) - low
    relative = dimensional_rmse.subtract(low, axis=1).divide(
        span.replace(0, 1.0), axis=1
    )
    fig, ax = plt.subplots(
        figsize=(max(12, 1.05 * len(relative.columns)), max(4, 0.48 * len(relative)))
    )
    _heatmap(
        ax,
        relative,
        title="Top-run dimensional RMSE (lower is better)",
        colorbar_label="Within-variable relative RMSE",
        cmap="YlOrRd",
        fmt=".3g",
        annotation_values=dimensional_rmse,
    )
    _finish(fig, output)


def chlorophyll_tradeoff_tables(
    archive: pd.DataFrame,
    components: pd.DataFrame,
    *,
    run_names: Sequence[str] = CHLOROPHYLL_EXPERIMENT_RUNS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return controlled O66X chlorophyll objective and RMSE comparisons."""

    valid_archive = archive.copy()
    if "Objective Status" in valid_archive:
        valid_archive = valid_archive.loc[valid_archive["Objective Status"].eq("valid")]
    finite_objectives = np.isfinite(
        valid_archive[list(cmo.OBJECTIVE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    ).all(axis=1)
    valid_archive = valid_archive.loc[finite_objectives]
    names = [
        name for name in run_names
        if valid_archive["Run Name"].astype(str).eq(name).any()
    ]
    columns = [
        column for column in [
            "Run Name", "Chl2cs1_m", "Chl2cs2_m", *cmo.OBJECTIVE_COLUMNS,
            cmo.GUARDRAIL_FEASIBLE_ATTR,
        ] if column in valid_archive
    ]
    overview = valid_archive.loc[
        valid_archive["Run Name"].astype(str).isin(names), columns
    ].copy()
    order = {name: index for index, name in enumerate(names)}
    overview["_order"] = overview["Run Name"].map(order)
    overview = overview.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    overview["Chl2c pair"] = overview.apply(
        lambda row: f"{float(row['Chl2cs1_m']):g}/{float(row['Chl2cs2_m']):g}",
        axis=1,
    )
    rows = components.loc[
        components["Run Name"].astype(str).isin(names)
        & components["include_in_total"].eq(True)
        & components["status"].eq("calculated")
    ].copy()
    rows["Target"] = rows.apply(
        lambda row: f"{row.get('label', row['component'])} [{COMPONENT_UNITS.get(str(row['component']), 'native units')}]",
        axis=1,
    )
    dimensional = rows.pivot_table(
        index="Run Name", columns="Target", values="rmse", aggfunc="last"
    ).reindex(names)
    return overview, dimensional


def plot_chlorophyll_tradeoffs(
    overview: pd.DataFrame,
    dimensional_rmse: pd.DataFrame,
    *,
    reference_run: str = "O66X_REPRO",
    output: Path | None = None,
) -> None:
    """Plot objective tradeoffs and dimensional-RMSE changes for Chl2c tests."""

    if overview.empty or dimensional_rmse.empty:
        return
    if reference_run not in dimensional_rmse.index:
        raise ValueError(f"Chlorophyll reference run {reference_run!r} is unavailable")
    delta = dimensional_rmse.subtract(dimensional_rmse.loc[reference_run], axis=1)
    relative_delta = delta.divide(
        dimensional_rmse.loc[reference_run].abs().replace(0, np.nan), axis=1
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(max(16, 1.0 * len(delta.columns) + 7), max(5, 0.5 * len(delta)))
    )
    for _, row in overview.iterrows():
        x_value = float(row[cmo.OBJECTIVE_COLUMNS[0]])
        y_value = float(row[cmo.OBJECTIVE_COLUMNS[1]])
        axes[0].scatter(
            x_value,
            y_value,
            s=65,
        )
        axes[0].annotate(
            f"{row['Run Name']}\n{row['Chl2c pair']}",
            (x_value, y_value),
            xytext=(5, 5), textcoords="offset points", fontsize=8,
        )
    axes[0].set(
        xlabel=figure_label(cmo.OBJECTIVE_COLUMNS[0]),
        ylabel=figure_label(cmo.OBJECTIVE_COLUMNS[1]),
        title="Controlled Chl2c objective tradeoffs",
    )
    axes[0].grid(alpha=0.25)
    limit = float(np.nanmax(np.abs(relative_delta.to_numpy(dtype=float))))
    limit = limit if np.isfinite(limit) and limit > 0 else 1.0
    image = axes[1].imshow(
        relative_delta.to_numpy(dtype=float), aspect="auto", interpolation="nearest",
        cmap="RdBu_r", vmin=-limit, vmax=limit,
    )
    axes[1].set_xticks(np.arange(len(delta.columns)), delta.columns, rotation=45, ha="right")
    axes[1].set_yticks(np.arange(len(delta.index)), delta.index)
    axes[1].set_title(
        f"RMSE change from {reference_run}\n"
        "color = relative change; text = dimensional change"
    )
    for row, column in np.argwhere(np.isfinite(relative_delta.to_numpy(dtype=float))):
        axes[1].text(
            column, row, f"{delta.iat[row, column]:.3g}",
            ha="center", va="center", fontsize=7,
        )
    figure.colorbar(image, ax=axes[1], shrink=0.82, label="Relative RMSE change (blue improves)")
    _finish(figure, output)


def plot_pareto_fronts(
    archive: pd.DataFrame,
    objective_columns: Sequence[str],
    *,
    maximum_rank: int,
    output: Path | None = None,
) -> None:
    """Restore explicit Pareto and near-Pareto rank curves."""

    cost, bottom_ph = objective_columns
    rank = pd.to_numeric(archive["Pareto Rank"], errors="coerce")
    fig, ax = plt.subplots(figsize=(10, 7.5))
    outside = rank.gt(maximum_rank) | rank.isna()
    ax.scatter(
        archive.loc[outside, cost], archive.loc[outside, bottom_ph],
        color="lightgray", alpha=0.55, s=30,
        label=f"Outside selected ranks (>{maximum_rank})", zorder=1,
    )
    colors = ["crimson", "darkorange", "goldenrod", "seagreen", "royalblue", "mediumpurple"]
    for rank_number in range(maximum_rank + 1):
        front = archive.loc[rank.eq(rank_number)].sort_values(cost)
        if front.empty:
            continue
        exact = rank_number == 0
        ax.plot(
            front[cost], front[bottom_ph], marker="o",
            linestyle="-" if exact else "--",
            linewidth=2.2 if exact else 1.35,
            color=colors[rank_number % len(colors)],
            label="Pareto front (rank 0)" if exact else f"Near-Pareto front (rank {rank_number})",
            zorder=3,
        )
        for _, row in front.iterrows():
            ax.annotate(str(row["Run Name"]), (row[cost], row[bottom_ph]),
                        xytext=(5, 5), textcoords="offset points", fontsize=7, alpha=0.85)
    ax.set(
        xlabel=f"{figure_label(cost)} (lower is better)",
        ylabel=f"{figure_label(bottom_ph)} (lower is better)",
        title=f"Pareto fronts through rank {maximum_rank}",
    )
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(fontsize=9)
    _finish(fig, output)


def optimizer_family_objective_space(
    archive: pd.DataFrame,
    objective_columns: Sequence[str],
    *,
    maximum_rank: int,
    output: Path | None = None,
) -> pd.DataFrame:
    """Show optimizer provenance, model year, and Pareto status together."""

    cost, bottom_ph = objective_columns
    required = ["Run Name", cost, bottom_ph, "Pareto Rank"]
    missing = sorted(set(required).difference(archive.columns))
    if missing:
        raise ValueError(f"Optimizer-family plot is missing columns: {missing}")
    data = archive.copy()
    data["Evidence Origin"] = data.get(
        "Evidence Origin",
        data["Run Name"].map(cmo.optimizer_family),
    ).fillna("Historical/manual")
    model_year = data.get(
        "dstart_year", pd.Series(np.nan, index=data.index, dtype=float)
    )
    data["Model Year"] = pd.to_numeric(model_year, errors="coerce")
    data["Pareto Rank"] = pd.to_numeric(data["Pareto Rank"], errors="coerce")
    data = data.dropna(subset=[cost, bottom_ph, "Pareto Rank"])
    years = sorted(data["Model Year"].dropna().astype(int).unique())
    markers = ["o", "s", "^", "D", "P", "X"]
    year_markers = {year: markers[index % len(markers)] for index, year in enumerate(years)}

    fig, ax = plt.subplots(figsize=(12, 8))
    for (family, year), rows in data.groupby(["Evidence Origin", "Model Year"], dropna=False):
        marker = year_markers.get(int(year), "o") if pd.notna(year) else "o"
        ax.scatter(
            rows[cost], rows[bottom_ph],
            color=OPTIMIZER_FAMILY_COLORS.get(str(family), "#999999"),
            marker=marker, s=48, alpha=0.7, edgecolors="none", zorder=2,
        )
    near = data["Pareto Rank"].between(1, maximum_rank)
    exact = data["Pareto Rank"].eq(0)
    ax.scatter(
        data.loc[near, cost], data.loc[near, bottom_ph],
        facecolors="none", edgecolors="black", linewidths=1.2, s=105,
        label=f"Near-Pareto ranks 1–{maximum_rank}", zorder=3,
    )
    ax.scatter(
        data.loc[exact, cost], data.loc[exact, bottom_ph],
        facecolors="none", edgecolors="black", marker="*", linewidths=1.5,
        s=230, label="Pareto rank 0", zorder=4,
    )
    family_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=7,
               markerfacecolor=color, markeredgecolor="none", label=figure_label(family))
        for family, color in OPTIMIZER_FAMILY_COLORS.items()
        if family in set(data["Evidence Origin"].astype(str))
    ]
    year_handles = [
        Line2D([0], [0], marker=marker, linestyle="none", color="0.3",
               markersize=7, label=str(year))
        for year, marker in year_markers.items()
    ]
    status_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=10,
               markerfacecolor="none", markeredgecolor="black",
               label=f"Near-Pareto ranks 1–{maximum_rank}"),
        Line2D([0], [0], marker="*", linestyle="none", markersize=13,
               markerfacecolor="none", markeredgecolor="black",
               label="Pareto rank 0"),
    ]
    first_legend = ax.legend(handles=family_handles, title="Optimizer family",
                             fontsize=8, loc="upper right")
    ax.add_artist(first_legend)
    ax.legend(handles=[*year_handles, *status_handles], title="Year / Pareto status",
              fontsize=8, loc="lower left")
    ax.set(
        xlabel=f"{figure_label(cost)} (lower is better)",
        ylabel=f"{figure_label(bottom_ph)} (lower is better)",
        title="Objective space by optimizer family",
    )
    ax.grid(alpha=0.25, linestyle="--")
    _finish(fig, output)
    return data[["Run Name", "Evidence Origin", "Model Year", "Pareto Rank", cost, bottom_ph]]


def objective_distributions(
    archive: pd.DataFrame,
    objective_columns: Sequence[str],
    *,
    output: Path | None = None,
) -> None:
    """Plot distributions of the completed canonical objectives."""

    data = archive[list(objective_columns)].apply(pd.to_numeric, errors="coerce").dropna()
    if data.empty:
        return
    fig, axes = plt.subplots(1, len(objective_columns), figsize=(12, 5), squeeze=False)
    for axis, column in zip(axes[0], objective_columns):
        values = data[column].to_numpy(dtype=float)
        violin = axis.violinplot(values, positions=[1], showextrema=False, showmedians=True)
        for body in violin["bodies"]:
            body.set_facecolor("#4C78A8")
            body.set_edgecolor("#1F3B5C")
            body.set_alpha(0.75)
        violin["cmedians"].set_color("black")
        jitter = np.linspace(-0.055, 0.055, len(values)) if len(values) > 1 else np.array([0.0])
        axis.scatter(1 + jitter, values, color="black", alpha=0.35, s=16, zorder=3)
        display_column = figure_label(column)
        axis.set_xticks([1], [display_column])
        axis.set_ylabel("Objective value")
        axis.set_title(f"{display_column} distribution")
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Completed objective distributions (n={len(data)})")
    _finish(fig, output)


def objective_heatmap(
    archive: pd.DataFrame,
    objective_columns: Sequence[str],
    *,
    selection: str = "best_by_pareto_rank",
    near_rank: int = 3,
    maximum_runs: int = 45,
    output: Path | None = None,
) -> pd.DataFrame:
    """Plot a ranked heatmap of objective values for leading completed runs."""

    required = [*objective_columns, "Pareto Rank", "Normalized Ideal Distance", "Run Name"]
    data = archive.loc[:, required].copy()
    for column in [*objective_columns, "Pareto Rank", "Normalized Ideal Distance"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=[*objective_columns, "Pareto Rank", "Normalized Ideal Distance"])
    if data.empty:
        return data
    if selection == "near_pareto":
        data = data.loc[data["Pareto Rank"].le(near_rank)]
    elif selection in {"top_third", "best_by_pareto_rank"}:
        data = data.sort_values(["Pareto Rank", "Normalized Ideal Distance"])
        data = data.head(max(1, int(np.ceil(len(data) / 3))))
    elif selection != "all":
        raise ValueError("selection must be 'best_by_pareto_rank', 'near_pareto', or 'all'")
    data = data.sort_values(["Pareto Rank", "Normalized Ideal Distance", objective_columns[0]])
    if maximum_runs > 0:
        data = data.head(maximum_runs)

    annotation_matrix = data[list(objective_columns) + ["Normalized Ideal Distance"]].copy()
    matrix = annotation_matrix.copy()
    for column in matrix.columns:
        low, high = pd.to_numeric(archive[column], errors="coerce").min(), pd.to_numeric(archive[column], errors="coerce").max()
        matrix[column] = (matrix[column] - low) / (high - low) if high > low else 0.0
    matrix.columns = [*objective_columns, "Normalized ideal distance"]
    matrix.index = [f"R{int(rank)} | {name}" for rank, name in zip(data["Pareto Rank"], data["Run Name"])]
    display_columns = {column: figure_label(column) for column in matrix.columns}
    matrix = matrix.rename(columns=display_columns)
    annotation_matrix = annotation_matrix.rename(columns=display_columns)

    fig, ax = plt.subplots(figsize=(11, max(5, 0.32 * len(matrix))))
    _heatmap(
        ax, matrix,
        title=f"Objective heatmap ({selection.replace('_', ' ')})",
        colorbar_label="Relative value within archive (lower is better)",
        cmap="viridis_r", fmt=".2f",
        annotation_values=annotation_matrix,
    )
    _finish(fig, output)
    return data


def plot_model_year_context(
    archive: pd.DataFrame,
    year_summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    objective_columns: Sequence[str],
    *,
    maximum_rank: int,
    output_directory: Path | None = None,
) -> None:
    """Plot global year context plus paired changes and match-group panels."""

    cost, bottom_ph = objective_columns
    year_values = pd.to_numeric(archive["dstart_year"], errors="coerce")
    years = sorted(year_values.dropna().astype(int).unique())
    colors = dict(zip(years, plt.cm.tab10(np.linspace(0, 1, max(1, len(years))))))
    fig, axes = plt.subplots(1, 2, figsize=(19, 7), gridspec_kw={"width_ratios": [2.4, 1]})
    objective_axis, coverage_axis = axes
    rank = pd.to_numeric(archive["Pareto Rank"], errors="coerce")
    for year in years:
        rows = archive.loc[year_values.eq(year)]
        objective_axis.scatter(rows[cost], rows[bottom_ph], color=colors[year], alpha=0.55,
                               s=42, label=str(year), zorder=2)
        exact = rows["Pareto Rank"].eq(0)
        near = rows["Pareto Rank"].between(1, maximum_rank)
        objective_axis.scatter(rows.loc[near, cost], rows.loc[near, bottom_ph], facecolors="none",
                               edgecolors=colors[year], s=105, linewidths=1.6, zorder=3)
        objective_axis.scatter(rows.loc[exact, cost], rows.loc[exact, bottom_ph], marker="*",
                               color=colors[year], edgecolors="black", s=220, linewidths=0.8, zorder=4)
    for _, pair in comparisons.iterrows():
        objective_axis.annotate(
            "", xy=(pair[f"Later {cost}"], pair[f"Later {bottom_ph}"]),
            xytext=(pair[f"Earlier {cost}"], pair[f"Earlier {bottom_ph}"]),
            arrowprops={"arrowstyle": "->", "color": "0.35", "alpha": 0.45}, zorder=1,
        )
    matched = archive.loc[archive.get("Cross-Year Parameter Match", False).fillna(False)]
    if not matched.empty:
        objective_axis.scatter(matched[cost], matched[bottom_ph], facecolors="none", edgecolors="black",
                               s=145, linewidths=1.5, label="Exact cross-year match", zorder=5)
    objective_axis.set(
        xlabel=figure_label(cost), ylabel=figure_label(bottom_ph),
        title="Global objective space",
    )
    objective_axis.grid(alpha=0.25)
    objective_axis.legend(title="Model year / marker", fontsize=9)
    coverage_axis.bar(
        year_summary["Model Year"].astype(str), year_summary["Runs"],
        color=[colors.get(int(year), "steelblue") for year in year_summary["Model Year"]],
    )
    coverage_axis.set(xlabel="Model year", ylabel="Usable runs", title="Archive coverage")
    coverage_axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Year context and exact cross-year matches", fontsize=15)
    _finish(fig, None if output_directory is None else output_directory / "canonical_model_year_context.png")

    if comparisons.empty:
        return
    plot_matched_year_changes(
        comparisons, objective_columns,
        output=None if output_directory is None else output_directory / "canonical_matched_year_changes.png",
    )
    plot_matched_parameter_groups(
        matched, comparisons, objective_columns, colors=colors,
        output=None if output_directory is None else output_directory / "canonical_matched_parameter_groups.png",
    )


def plot_matched_year_changes(
    comparisons: pd.DataFrame,
    objective_columns: Sequence[str],
    *,
    output: Path | None = None,
    additional_metrics: Sequence[str] = (),
) -> None:
    """Plot later-minus-earlier objective changes for exact parameter matches."""

    if comparisons.empty:
        return
    metrics = [*objective_columns, *additional_metrics]
    labels = comparisons["Earlier Run"].astype(str) + " → " + comparisons["Later Run"].astype(str)
    positions = np.arange(len(comparisons))
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(max(14, 5 * len(metrics) + 4), max(6, 0.4 * len(comparisons) + 2)),
        sharey=True, squeeze=False,
    )
    for axis, metric in zip(axes[0], metrics):
        column = f"Change in {metric}"
        title = f"Change in {figure_label(metric)}"
        values = pd.to_numeric(comparisons[column], errors="coerce")
        point_colors = np.where(values <= 0, "seagreen", "firebrick")
        axis.axvline(0, color="black", linewidth=1.1)
        axis.hlines(positions, 0, values, color=point_colors, alpha=0.55)
        axis.scatter(values, positions, color=point_colors, s=60, zorder=3)
        axis.set(xlabel="Later minus earlier (negative is better)", title=title)
        axis.grid(axis="x", alpha=0.25)
    axes[0, 0].set_yticks(positions, labels, fontsize=9)
    axes[0, 0].invert_yaxis()
    fig.suptitle("Exact parameter matches: performance change", fontsize=15)
    _finish(fig, output)


def plot_matched_parameter_groups(
    matched: pd.DataFrame,
    comparisons: pd.DataFrame,
    objective_columns: Sequence[str],
    *,
    colors: Mapping[int, Any] | None = None,
    output: Path | None = None,
) -> None:
    """Plot one objective-space panel per exact biological parameter group."""

    if "Parameter Match Group" not in matched or matched.empty:
        return
    cost, bottom_ph = objective_columns
    if colors is None:
        years = sorted(matched["dstart_year"].dropna().astype(int).unique())
        colors = dict(zip(years, plt.cm.tab10(np.linspace(0, 1, max(1, len(years))))))
    groups = list(matched.groupby("Parameter Match Group", sort=True))
    columns = 2
    rows = int(np.ceil(len(groups) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(16, 5 * rows), squeeze=False)
    offsets = [(7, 8), (7, -15), (-7, 8), (-7, -15)]
    for panel, (axis, (group_id, members)) in enumerate(zip(axes.ravel(), groups), start=1):
        group_pairs = (
            comparisons if comparisons.empty
            else comparisons.loc[comparisons["Parameter Match Group"].eq(group_id)]
        )
        for _, pair in group_pairs.iterrows():
            axis.annotate("", xy=(pair[f"Later {cost}"], pair[f"Later {bottom_ph}"]),
                          xytext=(pair[f"Earlier {cost}"], pair[f"Earlier {bottom_ph}"]),
                          arrowprops={"arrowstyle": "->", "color": "0.55", "alpha": 0.55})
        for position, (_, member) in enumerate(members.sort_values("dstart_year").iterrows()):
            year = int(member["dstart_year"])
            offset = offsets[position % len(offsets)]
            axis.scatter(member[cost], member[bottom_ph], color=colors.get(year, "steelblue"),
                         edgecolors="black", s=85, zorder=3)
            axis.annotate(str(member["Run Name"]), (member[cost], member[bottom_ph]),
                          xytext=offset, textcoords="offset points", fontsize=9,
                          ha="left" if offset[0] > 0 else "right",
                          bbox={"boxstyle": "round,pad=0.2", "fc": "white", "alpha": 0.75, "ec": "none"})
        axis.set(xlabel=figure_label(cost), ylabel=figure_label(bottom_ph),
                 title=f"Match group {panel}")
        axis.margins(0.22)
        axis.grid(alpha=0.25)
    for axis in axes.ravel()[len(groups):]:
        axis.set_visible(False)
    fig.suptitle("Matched runs grouped by identical biological parameters", fontsize=15, y=0.998)
    _finish(fig, output)


def plot_parameter_evidence(
    archive: pd.DataFrame,
    numeric_parameters: Sequence[str],
    categorical_screening: pd.DataFrame,
    *,
    output_directory: Path | None = None,
) -> None:
    """Restore disjoint distributions, categorical intervals, parallel lines, and pairwise views."""

    parameters = [p for p in numeric_parameters if p in archive][:12]
    if parameters:
        fig, axes = plt.subplots(len(parameters), 1, figsize=(10, 2.8 * len(parameters)), squeeze=False)
        for ax, parameter in zip(axes.ravel(), parameters):
            values = pd.to_numeric(archive[parameter], errors="coerce")
            good = values.loc[archive["Near Pareto"]].dropna()
            other = values.loc[~archive["Near Pareto"]].dropna()
            usable = values.dropna()
            bins = np.histogram_bin_edges(usable, bins=min(15, max(5, int(np.sqrt(len(usable))))))
            ax.hist(other, bins=bins, density=True, color="lightgray", alpha=0.75,
                    label=f"Other runs (n={len(other)})")
            ax.hist(good, bins=bins, density=True, color="seagreen", alpha=0.55,
                    label=f"Pareto + near-Pareto (n={len(good)})")
            ax.set(xlabel=parameter, ylabel="Empirical density")
            ax.legend(fontsize=8)
        fig.suptitle("Parameter values represented among promising runs", fontsize=14)
        _finish(fig, None if output_directory is None else output_directory / "canonical_promising_numeric_distributions.png")

    if not categorical_screening.empty:
        for parameter, group in categorical_screening.groupby("Parameter", sort=False):
            fig, ax = plt.subplots(figsize=(8, 4))
            categories = group["Category"].astype(str)
            values = group["P(Promising | Category)"].astype(float)
            ax.bar(categories, values, color="seagreen")
            ax.errorbar(categories, values,
                        yerr=[values - group["95% Low"], group["95% High"] - values],
                        fmt="none", ecolor="black", capsize=3)
            ax.set(ylim=(0, 1), ylabel="Probability of Pareto/near-Pareto status", title=str(parameter))
            ax.tick_params(axis="x", rotation=25)
            slug = str(parameter).replace("/", "_").replace(" ", "_")
            _finish(fig, None if output_directory is None else output_directory / f"canonical_promising_categorical_{slug}.png")

    parallel_parameters = parameters[:6]
    if len(parallel_parameters) >= 2:
        numeric = archive[parallel_parameters].apply(pd.to_numeric, errors="coerce")
        normalized = numeric.copy()
        for parameter in parallel_parameters:
            low, high = numeric[parameter].min(), numeric[parameter].max()
            normalized[parameter] = (numeric[parameter] - low) / (high - low) if high > low else 0.5
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(parallel_parameters))
        for index, row in normalized.loc[~archive["Near Pareto"]].iterrows():
            ax.plot(x, row, color="lightgray", alpha=0.18, linewidth=0.8)
        for index, row in normalized.loc[archive["Near Pareto"]].iterrows():
            ax.plot(x, row, color="seagreen", alpha=0.8, linewidth=1.8)
        ax.set_xticks(x, parallel_parameters, rotation=30, ha="right")
        ax.set(ylabel="Position within tested range", ylim=(-0.02, 1.02),
               title="Promising parameter-space pattern (green)")
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        _finish(fig, None if output_directory is None else output_directory / "canonical_promising_parallel_coordinates.png")

    pair_parameters = parameters[:4]
    if len(pair_parameters) >= 2:
        size = len(pair_parameters)
        fig, axes = plt.subplots(size, size, figsize=(3 * size, 3 * size))
        for row_index, y_parameter in enumerate(pair_parameters):
            for column_index, x_parameter in enumerate(pair_parameters):
                ax = axes[row_index, column_index]
                if row_index == column_index:
                    ax.hist(pd.to_numeric(archive[x_parameter], errors="coerce").dropna(), bins=12, color="lightgray")
                else:
                    ax.scatter(archive[x_parameter], archive[y_parameter],
                               c=np.where(archive["Near Pareto"], "seagreen", "lightgray"),
                               alpha=0.65, s=22)
                if row_index == size - 1:
                    ax.set_xlabel(x_parameter, rotation=20, ha="right")
                else:
                    ax.set_xticklabels([])
                if column_index == 0:
                    ax.set_ylabel(y_parameter)
                else:
                    ax.set_yticklabels([])
        fig.suptitle("Pairwise parameter regions; green = Pareto/near-Pareto", fontsize=14)
        _finish(fig, None if output_directory is None else output_directory / "canonical_promising_pairwise_regions.png")


def plot_focused_parameter(
    archive: pd.DataFrame,
    parameter: str | None,
    *,
    maximum_rank: int,
    output_directory: Path | None = None,
) -> None:
    if not parameter:
        return
    if parameter not in archive:
        print(f"Focused parameter {parameter!r} is unavailable; plot omitted.")
        return
    values = pd.to_numeric(archive[parameter], errors="coerce")
    usable = values.dropna()
    if usable.empty:
        print(f"Focused parameter {parameter!r} has no numeric values; plot omitted.")
        return
    selected = pd.to_numeric(archive["Pareto Rank"], errors="coerce").le(maximum_rank)
    bins = np.histogram_bin_edges(usable, bins=min(15, max(5, int(np.sqrt(len(usable))))))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(values.loc[~selected].dropna(), bins=bins, density=True, color="lightgray", alpha=0.75,
            label=f"Other runs (n={values.loc[~selected].notna().sum()})")
    ax.hist(values.loc[selected].dropna(), bins=bins, density=True, color="seagreen", alpha=0.55,
            label=f"Pareto ranks 0–{maximum_rank} (n={values.loc[selected].notna().sum()})")
    ax.set(xlabel=parameter, ylabel="Empirical density", title=f"Focused promising-value distribution: {parameter}")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend()
    slug = parameter.replace("/", "_").replace(" ", "_")
    _finish(fig, None if output_directory is None else output_directory / f"canonical_focused_distribution_{slug}.png")


def plot_nonlinear_importance(
    performance: pd.DataFrame,
    importance: pd.DataFrame,
    objectives: Sequence[str],
    *,
    output_directory: Path | None = None,
) -> None:
    if performance.empty or importance.empty:
        return
    for objective in objectives:
        model = performance.loc[
            performance["Objective"].eq(objective)
            & performance["Model"].eq("Mixed-type Random Forest")
        ]
        if model.empty or float(model.iloc[0]["Held-out R2"]) <= 0:
            print(f"{objective}: validated importance is inconclusive; plot omitted.")
            continue
        data = importance.loc[importance["Objective"].eq(objective)].nsmallest(15, "Rank").sort_values("Mean_Importance")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(data["Parameter"], data["Mean_Importance"], xerr=data["SD_Importance"],
                color="tab:blue", alpha=0.8)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set(xlabel="Held-out MAE increase when permuted", title=f"Validated importance: {figure_label(objective)}")
        ax.grid(axis="x", alpha=0.3, linestyle="--")
        slug = objective.lower().replace(" ", "_")
        _finish(fig, None if output_directory is None else output_directory / f"canonical_validated_importance_{slug}.png")


def component_heatmaps(
    components: pd.DataFrame,
    archive: pd.DataFrame,
    *,
    maximum_runs: int = 40,
    output_directory: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plot selected and all-run canonical component contribution heatmaps."""

    valid = components.loc[
        components["include_in_total"].astype(bool)
        & components["status"].eq("calculated")
    ].copy()
    matrix = valid.pivot_table(index="Run Name", columns="label", values="weighted_contribution", aggfunc="first")
    ordering = archive.sort_values(["Pareto Rank", "Canonical Cost"])["Run Name"]
    matrix = matrix.reindex([name for name in ordering if name in matrix.index])
    selected = matrix.head(maximum_runs)
    if not selected.empty:
        fig, ax = plt.subplots(figsize=(15, max(7, 0.28 * len(selected))))
        _heatmap(ax, selected, title=f"Component contributions: first {len(selected)} ranked runs",
                 colorbar_label="Weighted contribution", cmap="magma")
        _finish(fig, None if output_directory is None else output_directory / "canonical_component_heatmap_ranked.png")
    if len(matrix) > len(selected):
        fig, ax = plt.subplots(figsize=(15, max(10, 0.18 * len(matrix))))
        _heatmap(ax, matrix, title="Component contributions: all valid runs",
                 colorbar_label="Weighted contribution", cmap="magma")
        ax.tick_params(axis="y", labelsize=5)
        _finish(fig, None if output_directory is None else output_directory / "canonical_component_heatmap_all_runs.png", dpi=250)
    return matrix, selected


def observation_year_context(
    components: pd.DataFrame,
    archive: pd.DataFrame,
    *,
    output: Path | None = None,
) -> pd.DataFrame:
    context = components.loc[components["include_in_total"].astype(bool)].merge(
        archive[["Run Name", "dstart_year"]].drop_duplicates("Run Name"),
        on="Run Name", how="left", validate="many_to_one",
    )
    context["Model Year"] = pd.to_numeric(context["dstart_year"], errors="coerce").astype("Int64")
    context = context.loc[context["Model Year"].notna()].copy()
    summary = context.groupby(["Model Year", "label"], dropna=False).agg(
        Observation_Count=("observation_count", "median"),
        Observation_SD=("observation_std_ddof0", "median"),
        Observational_Error=("observational_error", "median"),
        Normalization_Variance=("normalization_variance", "median"),
        Runs=("Run Name", "nunique"),
    ).reset_index()
    metrics = [
        ("Observation_Count", "Median observation count", "viridis", ".0f"),
        ("Observation_SD", "Observed standard deviation", "cividis", ".2g"),
        ("Normalization_Variance", "Normalization variance", "magma", ".2g"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    for ax, (column, title, cmap, fmt) in zip(axes, metrics):
        table = summary.pivot(index="Model Year", columns="label", values=column)
        _heatmap(ax, table, title=title, colorbar_label=column.replace("_", " "), cmap=cmap, fmt=fmt)
    fig.suptitle("Observation and normalization context by model year", fontsize=15)
    _finish(fig, output)
    return summary


def station_diagnostics(
    archive: pd.DataFrame,
    run_names: Sequence[str],
    *,
    cost_root: Path,
    output_directory: Path | None = None,
) -> pd.DataFrame:
    """Calculate and plot station/depth pH and oxygen RMSE, bias, and counts."""

    if not run_names:
        return pd.DataFrame()
    from netCDF4 import Dataset

    records: list[dict[str, Any]] = []
    lookup = archive.drop_duplicates("Run Name").set_index("Run Name")
    for run_name in run_names:
        if run_name not in lookup.index:
            print(f"Station diagnostic run {run_name!r} is absent; skipped.")
            continue
        cost_name = str(lookup.loc[run_name, "Cost File"])
        path = Path(cost_name)
        if not path.is_absolute():
            path = cost_root / path
        if not path.is_file():
            print(f"Station diagnostic cost file is missing: {path}")
            continue
        with Dataset(path) as dataset:
            sites = [str(value) for value in dataset.variables["Site"][:]]
            depths = [str(value) for value in dataset.variables["Depth"][:]]
            for variable, model_name, observation_name in (
                ("pH", "pH_mod", "pH_obs"),
                ("Oxygen", "oxygen_mod", "oxygen_obs"),
            ):
                model = np.ma.asarray(dataset.variables[model_name][:], dtype=float).filled(np.nan)
                observation = np.ma.asarray(dataset.variables[observation_name][:], dtype=float).filled(np.nan)
                for site_index, site in enumerate(sites):
                    for depth_index, depth in enumerate(depths):
                        m = model[site_index, depth_index]
                        o = observation[site_index, depth_index]
                        paired = np.isfinite(m) & np.isfinite(o)
                        residual = m[paired] - o[paired]
                        records.append({
                            "Run Name": run_name, "Variable": variable, "Station": site, "Depth": depth,
                            "Count": int(paired.sum()),
                            "RMSE": float(np.sqrt(np.mean(residual**2))) if residual.size else np.nan,
                            "Bias": float(np.mean(residual)) if residual.size else np.nan,
                        })
    diagnostics = pd.DataFrame(records)
    for run_name, run_data in diagnostics.groupby("Run Name", sort=False):
        fig, axes = plt.subplots(2, 3, figsize=(18, 8))
        for row, variable in enumerate(("pH", "Oxygen")):
            subset = run_data.loc[run_data["Variable"].eq(variable)]
            for column, metric in enumerate(("RMSE", "Bias", "Count")):
                table = subset.pivot(index="Station", columns="Depth", values=metric)
                station_order = [station for station in lookup_station_order(subset) if station in table.index]
                table = table.reindex(station_order)
                cmap = "magma" if metric == "RMSE" else ("coolwarm" if metric == "Bias" else "viridis")
                fmt = ".0f" if metric == "Count" else ".2g"
                _heatmap(axes[row, column], table, title=f"{variable} {metric}", colorbar_label=metric, cmap=cmap, fmt=fmt)
                for label in axes[row, column].get_yticklabels():
                    if label.get_text() in UPPER_BAY_STATIONS:
                        label.set_color("crimson")
                        label.set_fontweight("bold")
        fig.suptitle(f"Station-resolved diagnostics: {run_name} (upper bay in red)", fontsize=15)
        slug = str(run_name).replace("/", "_")
        _finish(fig, None if output_directory is None else output_directory / f"canonical_station_diagnostics_{slug}.png")
    return diagnostics


def lookup_station_order(frame: pd.DataFrame) -> list[str]:
    preferred = ["BR", "MV", "QP", "TW", "GB", "GD", "PD", "CP", "NP", "PP", "MH", "SR"]
    present = frame["Station"].dropna().astype(str).unique().tolist()
    return [station for station in preferred if station in present] + sorted(set(present) - set(preferred))


def linked_run_trajectories(
    archive: pd.DataFrame,
    components: pd.DataFrame,
    objective_columns: Sequence[str],
    *,
    maximum_groups: int = 8,
    output_directory: Path | None = None,
) -> pd.DataFrame:
    """Plot multi-year objective and component trajectories for exact parameter groups."""

    if "Parameter Match Group" not in archive:
        return pd.DataFrame()
    matched = archive.loc[archive.get("Cross-Year Parameter Match", False).fillna(False)].copy()
    groups = [item for item in matched.groupby("Parameter Match Group", sort=True)
              if pd.to_numeric(item[1]["dstart_year"], errors="coerce").nunique() >= 2]
    groups = groups[:maximum_groups]
    if not groups:
        return pd.DataFrame()
    cost, bottom_ph = objective_columns
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    selected_names: list[str] = []
    for position, (group_id, members) in enumerate(groups, start=1):
        members = members.sort_values("dstart_year")
        selected_names.extend(members["Run Name"].tolist())
        label = f"Group {position}: " + " → ".join(members["Run Name"].astype(str))
        for axis, objective in zip(axes, (cost, bottom_ph)):
            axis.plot(members["dstart_year"], members[objective], marker="o", label=label)
            display_objective = figure_label(objective)
            axis.set(xlabel="Model year", ylabel=display_objective,
                     title=f"Linked-run trajectory: {display_objective}")
            axis.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    _finish(fig, None if output_directory is None else output_directory / "canonical_linked_objective_trajectories.png")

    selected = components.loc[
        components["Run Name"].isin(selected_names)
        & components["include_in_total"].astype(bool)
        & components["status"].eq("calculated")
    ].merge(archive[["Run Name", "dstart_year"]], on="Run Name", how="left")
    matrix = selected.pivot_table(index=["dstart_year", "Run Name"], columns="label",
                                  values="weighted_contribution", aggfunc="first").sort_index()
    if not matrix.empty:
        matrix.index = [f"{int(year)} | {run}" for year, run in matrix.index]
        fig, ax = plt.subplots(figsize=(15, max(6, 0.35 * len(matrix))))
        _heatmap(ax, matrix, title="Linked-run component contributions by year",
                 colorbar_label="Weighted contribution", cmap="magma")
        _finish(fig, None if output_directory is None else output_directory / "canonical_linked_component_trajectories.png")
    return matrix


def _pareto_points(points: np.ndarray) -> np.ndarray:
    keep = np.ones(len(points), dtype=bool)
    for i, point in enumerate(points):
        if not keep[i]:
            continue
        dominated = np.all(points <= point, axis=1) & np.any(points < point, axis=1)
        if dominated.any():
            keep[i] = False
    return points[keep]


def _hypervolume_2d(points: np.ndarray, reference: np.ndarray) -> float:
    front = _pareto_points(points)
    front = front[np.argsort(front[:, 0])]
    area = 0.0
    previous_y = reference[1]
    for x, y in front:
        if x < reference[0] and y < previous_y:
            area += (reference[0] - x) * (previous_y - y)
            previous_y = y
    return float(area)


def _pareto_ranks_2d(points: np.ndarray) -> np.ndarray:
    """Return non-domination ranks for finite two-objective minimization points."""

    ranks = np.full(len(points), -1, dtype=int)
    remaining = list(range(len(points)))
    rank = 0
    while remaining:
        front = []
        for index in remaining:
            candidate = points[index]
            dominated = any(
                np.all(points[other] <= candidate) and np.any(points[other] < candidate)
                for other in remaining if other != index
            )
            if not dominated:
                front.append(index)
        ranks[front] = rank
        remaining = [index for index in remaining if index not in set(front)]
        rank += 1
    return ranks


def pareto_front_evolution(
    study: Any,
    objective_columns: Sequence[str],
    *,
    maximum_rank: int = 3,
    output: Path | None = None,
) -> pd.DataFrame:
    """Plot cumulative Pareto and near-Pareto fronts at study checkpoints."""

    try:
        import optuna
    except ImportError:
        return pd.DataFrame()
    complete = [
        trial for trial in sorted(study.trials, key=lambda trial: trial.number)
        if trial.state == optuna.trial.TrialState.COMPLETE
        and trial.values is not None and len(trial.values) >= 2
        and np.isfinite(trial.values[:2]).all()
    ]
    if not complete:
        return pd.DataFrame()
    values = np.array([trial.values[:2] for trial in complete], dtype=float)
    checkpoint_indices = np.unique(np.linspace(0, len(complete) - 1, min(6, len(complete)), dtype=int))
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
    axes = axes.ravel()
    colors = ["crimson", "darkorange", "goldenrod", "seagreen"]
    records = []
    for panel, checkpoint in enumerate(checkpoint_indices):
        axis = axes[panel]
        observed = values[: checkpoint + 1]
        ranks = _pareto_ranks_2d(observed)
        axis.scatter(observed[:, 0], observed[:, 1], color="lightgray", s=18, alpha=0.45)
        for rank in range(maximum_rank + 1):
            front = observed[ranks == rank]
            if len(front) == 0:
                continue
            front = front[np.argsort(front[:, 0])]
            axis.plot(
                front[:, 0], front[:, 1], marker="o",
                linestyle="-" if rank == 0 else "--",
                color=colors[rank % len(colors)],
                linewidth=2.0 if rank == 0 else 1.1,
                markersize=4,
                label="Pareto" if rank == 0 else f"Rank {rank}",
            )
        trial_number = complete[checkpoint].number
        axis.set_title(f"Through trial {trial_number} (n={checkpoint + 1})")
        axis.grid(alpha=0.2)
        records.append({"Trial Number": trial_number, "Completed Trials": checkpoint + 1})
    for axis in axes[len(checkpoint_indices):]:
        axis.set_visible(False)
    axes[0].legend(fontsize=8)
    figure.supxlabel(f"{figure_label(objective_columns[0])} (lower is better)")
    figure.supylabel(f"{figure_label(objective_columns[1])} (lower is better)")
    figure.suptitle("Cumulative Pareto and near-Pareto front evolution")
    _finish(figure, output)
    return pd.DataFrame(records)


def optimization_progress(
    study: Any,
    objective_columns: Sequence[str],
    *,
    reference_point: Sequence[float] | None = None,
    output_directory: Path | None = None,
) -> pd.DataFrame:
    """Plot trial states, cumulative best objectives, and 2-D hypervolume."""

    try:
        import optuna
    except ImportError:
        print("Optuna is unavailable; optimization-progress plots were skipped.")
        return pd.DataFrame()
    trials = list(study.trials)
    if not trials:
        return pd.DataFrame()
    states = pd.Series([trial.state.name for trial in trials]).value_counts()
    origins = pd.Series([_trial_optimizer_family(trial) for trial in trials]).value_counts()
    complete = [
        trial
        for trial in trials
        if trial.state == optuna.trial.TrialState.COMPLETE
        and trial.values is not None
        and len(trial.values) >= 2
        and np.isfinite(trial.values[:2]).all()
        and all(
            float(value) <= 0
            for value in trial.system_attrs.get("constraints", [])
        )
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].bar(states.index, states.values, color="steelblue")
    axes[0].set(ylabel="Trials", title="Study trial states")
    axes[1].bar(
        [figure_label(origin) for origin in origins.index], origins.values,
        color=[OPTIMIZER_FAMILY_COLORS.get(str(origin), "#999999") for origin in origins.index],
    )
    axes[1].set(ylabel="Trials", title="Historical versus generated trials")
    axes[1].tick_params(axis="x", rotation=25)
    _finish(fig, None if output_directory is None else output_directory / "canonical_trial_states.png")
    if not complete:
        return pd.DataFrame()
    complete.sort(key=lambda trial: trial.number)
    values = np.array([trial.values[:2] for trial in complete], dtype=float)
    maximum = np.nanmax(values, axis=0)
    if reference_point is None:
        reference = maximum * 1.05
        reference = np.where(reference > maximum, reference, maximum + 1.0)
    else:
        reference = np.asarray(reference_point, dtype=float)
        if reference.shape != (2,) or not np.isfinite(reference).all():
            raise ValueError("The hypervolume reference point must contain two finite values")
    records = []
    for index, trial in enumerate(complete):
        observed = values[: index + 1]
        records.append({
            "Trial Number": trial.number,
            f"Best {objective_columns[0]}": observed[:, 0].min(),
            f"Best {objective_columns[1]}": observed[:, 1].min(),
            "Pareto Hypervolume": _hypervolume_2d(observed, reference),
            "Evidence Origin": _trial_optimizer_family(trial),
        })
    progress = pd.DataFrame(records)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].plot(progress["Trial Number"], progress[f"Best {objective_columns[0]}"],
                 label=figure_label(objective_columns[0]))
    axes[0].plot(progress["Trial Number"], progress[f"Best {objective_columns[1]}"],
                 label=figure_label(objective_columns[1]))
    axes[0].set(xlabel="Completed trial number", ylabel="Best attained value", title="Objective progress")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)
    axes[1].plot(progress["Trial Number"], progress["Pareto Hypervolume"], color="seagreen")
    axes[1].set(xlabel="Completed trial number", ylabel="Dominated hypervolume", title="Pareto-front progress")
    axes[1].grid(alpha=0.25)
    active_family = "Canonical CBN TPE"
    active = progress["Evidence Origin"].eq(active_family)
    if active.any():
        first_active = int(progress.loc[active, "Trial Number"].min())
        for axis in axes:
            axis.axvline(first_active, color=OPTIMIZER_FAMILY_COLORS[active_family],
                         linestyle="--", linewidth=1.4, alpha=0.85)
        axes[0].text(first_active, axes[0].get_ylim()[1], " first CBN",
                     color=OPTIMIZER_FAMILY_COLORS[active_family],
                     fontsize=8, va="top", ha="left")
    _finish(fig, None if output_directory is None else output_directory / "canonical_optimization_progress.png")
    return progress


def tpe_preferences(
    study: Any,
    sampler: Any,
    numeric_bounds: Mapping[str, tuple[float, float]],
    categorical_choices: Mapping[str, Sequence[Any]],
    *,
    seed: int,
    output_directory: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Restore the original TPE l(x) versus g(x) diagnostics."""

    if not numeric_bounds and not categorical_choices:
        return {}
    import optuna
    from . import candidate_parameter_utils as cpu

    # These diagnostics depend on Optuna's TPE internals.  Canonical studies
    # may legitimately use another sampler (for example NSGA-II), in which
    # case there is no TPE l(x)/g(x) preference distribution to inspect.
    if not isinstance(sampler, optuna.samplers.TPESampler):
        print(
            "TPE diagnostic not applicable: the current study uses "
            f"{type(sampler).__name__}; a TPESampler is required."
        )
        return {}

    search_space = {
        parameter: optuna.distributions.FloatDistribution(*bounds)
        for parameter, bounds in numeric_bounds.items()
    }
    search_space.update({
        parameter: optuna.distributions.CategoricalDistribution(choices)
        for parameter, choices in categorical_choices.items()
    })
    try:
        good, other, metadata = cpu.tpe_distribution_samples(study, sampler, search_space, seed=seed)
    except (RuntimeError, ValueError) as error:
        print(f"Exact TPE diagnostic unavailable: {error}")
        return {}
    display_tables: dict[str, pd.DataFrame] = {"metadata": pd.DataFrame([metadata])}
    for parameter, bounds in numeric_bounds.items():
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(other[parameter], bins=30, density=True, color="lightgray", alpha=0.75,
                label="TPE less-promising model g(x)")
        ax.hist(good[parameter], bins=30, density=True, color="seagreen", alpha=0.55,
                label="TPE promising model l(x)")
        ax.axvline(bounds[0], color="darkorange", linestyle="--", label="Candidate bounds")
        ax.axvline(bounds[1], color="darkorange", linestyle="--")
        ax.set(xlabel=parameter, ylabel="Sampled model density", title=f"TPE preference: {parameter}")
        ax.legend(fontsize=8)
        slug = parameter.replace("/", "_").replace(" ", "_")
        _finish(fig, None if output_directory is None else output_directory / f"canonical_tpe_preference_{slug}.png")
    for parameter in categorical_choices:
        comparison = pd.concat([
            good[parameter].value_counts(normalize=True).rename("Promising l(x)"),
            other[parameter].value_counts(normalize=True).rename("Less-promising g(x)"),
        ], axis=1).fillna(0)
        comparison["Preference ratio l/g"] = comparison["Promising l(x)"] / comparison["Less-promising g(x)"].replace(0, np.nan)
        display_tables[parameter] = comparison
    return display_tables


def inactive_parameter_diagnostics(
    archive: pd.DataFrame,
    priors: pd.DataFrame,
    parameters: Sequence[str],
    *,
    maximum_rank: int,
    output_directory: Path | None = None,
) -> pd.DataFrame:
    """Plot fixed/reserve history with current values and proposed bounds."""

    if not parameters:
        return pd.DataFrame()
    lookup = priors.set_index("parameter", drop=False)
    rows = []
    promising = pd.to_numeric(archive["Pareto Rank"], errors="coerce").le(maximum_rank)
    for parameter in parameters:
        if parameter not in lookup.index or parameter not in archive:
            continue
        prior = lookup.loc[parameter]
        if prior["decision"] not in {"fixed", "reserve"}:
            continue
        values = pd.to_numeric(archive[parameter], errors="coerce")
        usable = values.dropna()
        if usable.empty:
            continue
        current = pd.to_numeric(pd.Series([prior.get("fixed_value")]), errors="coerce").iloc[0]
        low = pd.to_numeric(pd.Series([prior.get("proposed_low")]), errors="coerce").iloc[0]
        high = pd.to_numeric(pd.Series([prior.get("proposed_high")]), errors="coerce").iloc[0]
        rows.append({"Parameter": parameter, "Decision": prior["decision"], "Current Value": current,
                     "Proposed Low": low, "Proposed High": high, "Usable Runs": len(usable),
                     "Promising Runs": int(values.loc[promising].notna().sum()),
                     "Tested Low": usable.min(), "Tested High": usable.max()})
        bins = np.histogram_bin_edges(usable, bins=min(15, max(5, int(np.sqrt(len(usable))))))
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.hist(values.loc[~promising].dropna(), bins=bins, density=True, color="lightgray", alpha=0.75,
                label="Other historical runs")
        ax.hist(values.loc[promising].dropna(), bins=bins, density=True, color="seagreen", alpha=0.55,
                label=f"Historical Pareto ranks 0–{maximum_rank}")
        if np.isfinite(current):
            ax.axvline(current, color="royalblue", linestyle="--", linewidth=1.8, label=f"Fixed value ({current:.4g})")
        if np.isfinite(low) and np.isfinite(high):
            ax.axvline(low, color="darkorange", linestyle=":", linewidth=1.8, label="Proposed bounds")
            ax.axvline(high, color="darkorange", linestyle=":", linewidth=1.8)
        ax.set(xlabel=parameter, ylabel="Empirical density", title=f"Inactive diagnostic: {parameter} ({prior['decision']})")
        ax.legend(fontsize=8)
        _finish(fig, None if output_directory is None else output_directory / f"canonical_inactive_parameter_{parameter}.png")
    return pd.DataFrame(rows)
