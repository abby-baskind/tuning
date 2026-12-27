#!/usr/bin/env python3
"""Figure-first reporting for the independent-validation workflow."""

from __future__ import annotations

import calendar
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .independent_validation_core import calculate_metrics, safe_name, weighted_median


OBSERVATION_COLOR = "#111111"
MODEL_COLOR = "#0072B2"
PROXY_COLOR = "#D55E00"
VARIABLE_COLORS = {
    "nox": "#0072B2",
    "nitrate": "#56B4E9",
    "ammonia": "#D55E00",
    "phosphate": "#009E73",
    "silicate": "#CC79A7",
    "temperature": "#D55E00",
    "salinity": "#0072B2",
    "chlorophyll": "#009E73",
}
NBC_LEGEND_LABELS = {
    "nox": ("Observed NO₃+NO₂", "Model NO₃"),
    "nitrate": ("Derived observed NO₃", "Model NO₃"),
    "ammonia": ("Observed NH₃", "Model NH₄"),
    "phosphate": ("Observed phosphate", "Model phosphate"),
    "silicate": ("Observed silicate", "Model silicate"),
    "temperature": ("Observed temperature", "Model temperature"),
    "salinity": ("Observed salinity", "Model salinity"),
    "chlorophyll": ("Observed chlorophyll-a", "Model chlorophyll1 + chlorophyll2"),
}


def _save_figure(fig: plt.Figure, path_without_suffix: Path) -> None:
    """Save a figure as a high-resolution PNG."""

    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_without_suffix.with_suffix(".png"), dpi=240, bbox_inches="tight")
    plt.close(fig)


def _metric_text(metrics: Mapping[str, object], units: str) -> str:
    """Compact dimensional statistics for a time-series panel."""

    correlation = metrics.get("correlation", np.nan)
    correlation_text = f"{correlation:.2f}" if np.isfinite(correlation) else "NA"
    return (
        f"n={int(metrics['n'])}   "
        f"bias={metrics['bias']:.2f} {units}   "
        f"MAE={metrics['mae']:.2f}   RMSE={metrics['rmse']:.2f}   "
        f"r={correlation_text}"
    )


def _run_title(title: str, run_name: str) -> str:
    return f"{run_name} — {title}" if run_name else title


def plot_chlorophyll_time_series(
    matched: pd.DataFrame, output_directory: Path, *, run_name: str = ""
) -> None:
    """Plot the full run-family chlorophyll record for every site in one figure."""

    sites = sorted(matched["site"].unique())
    columns = 3
    rows = int(np.ceil(len(sites) / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(17, max(7.0, 3.2 * rows)),
        sharex=True,
        squeeze=False,
    )
    for axis, site in zip(axes.ravel(), sites):
        data = matched.loc[matched["site"].eq(site)].sort_values("date")
        metrics = calculate_metrics(data["model_value"], data["observation_value"])
        for group_number, (_, annual) in enumerate(data.groupby("year", sort=True)):
            axis.plot(
                annual["date"],
                annual["observation_value"],
                color=OBSERVATION_COLOR,
                marker="o",
                markersize=1.8,
                linewidth=0.55,
                label="Observed chlorophyll" if group_number == 0 else None,
            )
            axis.plot(
                annual["date"],
                annual["model_value"],
                color=MODEL_COLOR,
                linewidth=0.8,
                label=(
                    "Model chlorophyll1 + chlorophyll2"
                    if group_number == 0
                    else None
                ),
            )
        axis.set_title(site, loc="left")
        axis.text(
            0.01,
            0.97,
            _metric_text(metrics, "µg L⁻¹"),
            transform=axis.transAxes,
            va="top",
            fontsize=7,
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none"},
        )
        axis.set_ylabel("µg L⁻¹")
        axis.grid(alpha=0.2)
        axis.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    unused_axes = axes.ravel()[len(sites):]
    if len(unused_axes):
        for axis in unused_axes:
            axis.axis("off")
        unused_axes[0].legend(
            handles,
            labels,
            loc="center",
            fontsize=9,
            frameon=False,
        )
    else:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.975),
            ncol=2,
            frameon=False,
        )
    fig.supxlabel("Local calendar date")
    fig.suptitle(
        _run_title("Daily surface chlorophyll validation — all sites and years", run_name),
        y=0.998,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    _save_figure(fig, output_directory / "chlorophyll_time_series_all_sites")


def _target_limits(points: pd.DataFrame) -> float:
    values = np.concatenate(
        [
            np.abs(points["target_x"].dropna().to_numpy(dtype=float)),
            np.abs(points["normalized_bias"].dropna().to_numpy(dtype=float)),
        ]
    )
    maximum = float(values.max()) if len(values) else 1.0
    return max(1.5, math_ceil_to_half(maximum * 1.15))


def math_ceil_to_half(value: float) -> float:
    """Round a positive axis limit upward to the nearest 0.5."""

    return np.ceil(value * 2) / 2


def plot_target_diagram(
    points: pd.DataFrame,
    output_path: Path,
    title: str,
    color_column: str,
    color_map: Mapping[str, str],
    marker_column: str | None = None,
    marker_map: Mapping[str, str] | None = None,
    color_labels: Mapping[str, str] | None = None,
    *,
    run_name: str = "",
) -> None:
    """Plot normalized Jolliff target statistics and dimensional skill statistics."""

    data = points.loc[
        points["target_x"].notna() & points["normalized_bias"].notna()
    ].copy()
    fig, (axis, information_axis) = plt.subplots(
        1,
        2,
        figsize=(14.5, 8),
        gridspec_kw={"width_ratios": [1.25, 1.0]},
    )
    limit = _target_limits(data)
    for radius in np.arange(0.5, limit + 0.01, 0.5):
        is_unit_nrmse = np.isclose(radius, 1.0)
        circle = plt.Circle(
            (0, 0),
            radius,
            fill=False,
            color="#444444" if is_unit_nrmse else "#BBBBBB",
            linewidth=1.8 if is_unit_nrmse else 0.6,
            alpha=0.95 if is_unit_nrmse else 0.6,
            zorder=2 if is_unit_nrmse else 1,
        )
        axis.add_patch(circle)
    axis.annotate(
        "nRMSE = 1",
        xy=(0.0, 1.0),
        xytext=(6, 6),
        textcoords="offset points",
        fontsize=8,
        fontweight="bold",
        color="#333333",
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1.5},
        zorder=4,
    )
    for _, row in data.iterrows():
        color = color_map.get(str(row[color_column]), "#666666")
        marker = "o"
        if marker_column and marker_map:
            marker = marker_map.get(str(row[marker_column]), "o")
        axis.scatter(
            row["target_x"],
            row["normalized_bias"],
            color=color,
            marker=marker,
            s=70,
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
        annotation_y = 4
        if marker_column and str(row[marker_column]) == "Exact + proxy":
            annotation_y = -11
        axis.annotate(
            str(row["point_label"]),
            (row["target_x"], row["normalized_bias"]),
            xytext=(4, annotation_y),
            textcoords="offset points",
            fontsize=7,
        )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlim(-limit, limit)
    axis.set_ylim(-limit, limit)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Signed normalized centered RMSE\n(negative = model variability too low)")
    axis.set_ylabel("Normalized bias")
    axis.set_title(_run_title(title, run_name))
    axis.grid(alpha=0.15)

    color_handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=color,
               markeredgecolor="black", label=(color_labels or {}).get(label, label))
        for label, color in color_map.items()
        if label in set(data[color_column].astype(str))
    ]
    marker_handles: list[Line2D] = []
    if marker_column and marker_map:
        marker_handles = [
            Line2D([0], [0], marker=marker, linestyle="", color="black", label=label)
            for label, marker in marker_map.items()
            if label in set(data[marker_column].astype(str))
        ]
    information_axis.axis("off")
    if color_handles or marker_handles:
        information_axis.legend(
            handles=color_handles + marker_handles,
            loc="upper left",
            fontsize=8,
            frameon=False,
        )

    statistics = []
    for _, row in data.iterrows():
        correlation = row.get("correlation", np.nan)
        statistics.append(
            [
                str(row["point_label"]),
                str(int(row["n"])),
                f"{row['bias']:.2f}",
                f"{row['rmse']:.2f}",
                f"{correlation:.2f}" if np.isfinite(correlation) else "NA",
                str(row.get("units", "")),
            ]
        )
    table = information_axis.table(
        cellText=statistics,
        colLabels=["Point", "n", "Bias", "RMSE", "r", "Units"],
        cellLoc="center",
        colLoc="center",
        colWidths=[0.28, 0.09, 0.14, 0.14, 0.10, 0.25],
        bbox=[0.0, 0.02, 1.0, 0.66],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.2)
    table.scale(1.0, 1.18)
    information_axis.text(
        0.0,
        0.71,
        "Statistics for each target point",
        transform=information_axis.transAxes,
        fontweight="bold",
        fontsize=10,
    )
    information_axis.text(
        0.0,
        0.685,
        "Bias and RMSE are dimensional and use the listed units.",
        transform=information_axis.transAxes,
        fontsize=7.5,
    )
    fig.tight_layout()
    _save_figure(fig, output_path)


def chlorophyll_target_points(matched: pd.DataFrame, period: str) -> pd.DataFrame:
    """Calculate one target point per NBFSMN station plus an all-station point."""

    if period == "pooled":
        data = matched
    else:
        data = matched.loc[matched["year"].eq(int(period))]
    rows: list[dict] = []
    for site, group in data.groupby("site", sort=True):
        metrics = calculate_metrics(group["model_value"], group["observation_value"])
        rows.append(
            {"site": site, "point_label": site, "units": "µg L⁻¹", **metrics}
        )
    metrics = calculate_metrics(data["model_value"], data["observation_value"])
    rows.append(
        {
            "site": "All stations",
            "point_label": "All",
            "units": "µg L⁻¹",
            **metrics,
        }
    )
    return pd.DataFrame(rows)


def plot_nbc_time_series(
    matched: pd.DataFrame, output_directory: Path, *, run_name: str = ""
) -> None:
    """Plot each NBC variable across all stations and model years in one figure."""

    for variable_key, variable_data in matched.groupby("variable_key", sort=True):
        stations = sorted(variable_data["observation_station"].unique())
        columns = 2
        rows = int(np.ceil(len(stations) / columns))
        fig, axes = plt.subplots(rows, columns, figsize=(13, 3.2 * rows), squeeze=False)
        for axis, station in zip(axes.ravel(), stations):
            data = variable_data.loc[
                variable_data["observation_station"].eq(station)
            ].sort_values("observation_time_local")
            metrics = calculate_metrics(data["model_value"], data["observation_value"])
            is_proxy = data["match_class"].iloc[0] == "nearby_proxy"
            model_color = PROXY_COLOR if is_proxy else MODEL_COLOR
            observation_legend, model_legend = NBC_LEGEND_LABELS[variable_key]
            if is_proxy:
                model_legend += " (proxy station)"
            for _, row in data.iterrows():
                axis.plot(
                    [row["observation_time_local"], row["observation_time_local"]],
                    [row["observation_value"], row["model_value"]],
                    color="#BBBBBB",
                    linewidth=0.5,
                    zorder=1,
                )
            axis.scatter(
                data["observation_time_local"],
                data["observation_value"],
                color=OBSERVATION_COLOR,
                s=18,
                label=observation_legend,
                zorder=3,
            )
            axis.scatter(
                data["observation_time_local"],
                data["model_value"],
                facecolors="none" if is_proxy else model_color,
                edgecolors=model_color,
                marker="s",
                s=25,
                label=model_legend,
                zorder=3,
            )
            proxy_label = " — nearby proxy" if is_proxy else ""
            axis.set_title(f"{station}{proxy_label}", loc="left", fontsize=10)
            axis.text(
                0.01,
                0.97,
                _metric_text(metrics, str(data["units"].iloc[0])),
                transform=axis.transAxes,
                va="top",
                fontsize=7,
                bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none"},
            )
            axis.grid(alpha=0.2)
            axis.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
            axis.set_ylabel(str(data["units"].iloc[0]))
        for axis in axes.ravel()[len(stations):]:
            axis.set_visible(False)
        axes.ravel()[0].legend(fontsize=7, loc="upper right")
        label = variable_data["variable_label"].iloc[0]
        fig.supxlabel("Eastern local collection time")
        fig.suptitle(_run_title(f"NBC {label} — all stations and years", run_name))
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        _save_figure(
            fig,
            output_directory / f"nbc_time_series_{safe_name(variable_key)}_all_sites",
        )


def nbc_target_points(matched: pd.DataFrame, category: str, period: str) -> pd.DataFrame:
    """Build exact-only and exact-plus-proxy points for each NBC variable."""

    data = matched.loc[matched["category"].eq(category)].copy()
    if period != "pooled":
        data = data.loc[data["year"].eq(int(period))]
    rows: list[dict] = []
    short_labels = {
        "nox": "NO₃+NO₂/NO₃",
        "nitrate": "NO₃/NO₃",
        "ammonia": "NH₃/NH₄",
        "phosphate": "Phosphate",
        "silicate": "Silicate",
        "temperature": "Temperature",
        "salinity": "Salinity",
        "chlorophyll": "Chlorophyll",
    }
    for variable_key, variable_data in data.groupby("variable_key", sort=True):
        variable_label = variable_data["variable_label"].iloc[0]
        subsets = {
            "Exact only": variable_data.loc[variable_data["match_class"].eq("exact_named")],
            "Exact + proxy": variable_data,
        }
        for station_scope, subset in subsets.items():
            metrics = calculate_metrics(subset["model_value"], subset["observation_value"])
            rows.append(
                {
                    "variable_key": variable_key,
                    "variable_label": variable_label,
                    "station_scope": station_scope,
                    "point_label": f"{short_labels[variable_key]} ({'E' if station_scope == 'Exact only' else 'E+P'})",
                    "units": str(variable_data["units"].iloc[0]),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def _reference_date(timestamp: pd.Timestamp) -> pd.Timestamp:
    """Map a timestamp to leap reference year 2000 for seasonal plotting."""

    return pd.Timestamp(year=2000, month=timestamp.month, day=timestamp.day)


def _seasonal_model_envelope(model_subset: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Calculate a circular ±window model envelope across all model years."""

    values = model_subset.copy()
    values["reference_date"] = values["model_date"].map(_reference_date)
    values["reference_day"] = values["reference_date"].dt.dayofyear
    rows = []
    for reference_date in pd.date_range("2000-01-01", "2000-12-31", freq="D"):
        day = reference_date.dayofyear
        difference = np.abs(values["reference_day"] - day)
        circular_difference = np.minimum(difference, 366 - difference)
        window = values.loc[circular_difference <= window_days, "model_value"].dropna()
        if window.empty:
            continue
        rows.append(
            {
                "reference_date": reference_date,
                "q05": window.quantile(0.05),
                "q95": window.quantile(0.95),
            }
        )
    return pd.DataFrame(rows)


def plot_carbon_seasonal_time_series(
    observations: pd.DataFrame,
    model: pd.DataFrame,
    comparisons: pd.DataFrame,
    output_directory: Path,
    window_days: int,
    *,
    run_name: str = "",
) -> None:
    """Plot PLT DIC/TA observations over earlier 07:30 model seasonal cycles."""

    for variable_key in ("dic", "ta"):
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        for axis, depth_label in zip(axes, ("Surface", "Bottom")):
            model_subset = model.loc[
                model["variable_key"].eq(variable_key)
                & model["depth_label"].eq(depth_label)
            ].copy()
            envelope = _seasonal_model_envelope(model_subset, window_days)
            axis.fill_between(
                envelope["reference_date"],
                envelope["q05"],
                envelope["q95"],
                color="#999999",
                alpha=0.18,
                label="All model years: seasonal 5th–95th percentile",
            )
            for model_year, annual in model_subset.groupby("model_year", sort=True):
                annual = annual.sort_values("model_date")
                x = annual["model_date"].map(_reference_date)
                rolling = annual["model_value"].rolling(
                    2 * window_days + 1, center=True, min_periods=window_days + 1
                ).median()
                axis.plot(x, rolling, linewidth=1.3, label=f"Model {model_year} 15-day median")

            observed = observations.loc[
                observations["variable_key"].eq(variable_key)
                & observations["depth_label"].eq(depth_label)
            ].copy()
            observed["plot_date"] = observed["observation_datetime"].map(_reference_date)
            for group_id, replicate_group in observed.groupby("replicate_group_id", sort=False):
                count = len(replicate_group)
                offsets = np.linspace(-0.12, 0.12, count) if count > 1 else np.array([0.0])
                for offset, (_, row) in zip(offsets, replicate_group.iterrows()):
                    marker_face = OBSERVATION_COLOR if row["source_complete"] else "none"
                    axis.scatter(
                        row["plot_date"] + pd.Timedelta(days=float(offset)),
                        row["observation_value"],
                        marker="o",
                        s=28,
                        facecolors=marker_face,
                        edgecolors=OBSERVATION_COLOR,
                        linewidth=0.8,
                        zorder=4,
                    )

            comparison_subset = comparisons.loc[
                comparisons["variable_key"].eq(variable_key)
                & comparisons["depth_label"].eq(depth_label)
                & comparisons["primary_summary_included"]
            ]
            median_difference = weighted_median(
                comparison_subset["cross_era_difference"],
                comparison_subset["replicate_weight"],
            )
            median_percent = weighted_median(
                comparison_subset["cross_era_percent_difference"],
                comparison_subset["replicate_weight"],
            )
            annotation = (
                f"observational samples={len(observed)}\n"
                f"sampling events={observed['replicate_group_id'].nunique()}\n"
                f"median model−observation={median_difference:.1f} µmol L⁻¹\n"
                f"median difference={median_percent:.1f}%"
            )
            axis.text(
                0.01,
                0.97,
                annotation,
                transform=axis.transAxes,
                va="top",
                fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            )
            axis.set_title(depth_label, loc="left")
            axis.set_ylabel("µmol L⁻¹")
            axis.grid(alpha=0.2)
        observation_handles = [
            Line2D([0], [0], marker="o", linestyle="", markerfacecolor=OBSERVATION_COLOR,
                   markeredgecolor=OBSERVATION_COLOR, label="Recent observation: source complete"),
            Line2D([0], [0], marker="o", linestyle="", markerfacecolor="none",
                   markeredgecolor=OBSERVATION_COLOR, label="Recent observation: source incomplete"),
        ]
        handles, labels = axes[0].get_legend_handles_labels()
        axes[0].legend(handles=handles + observation_handles, labels=labels + [h.get_label() for h in observation_handles],
                       loc="upper right", fontsize=8)
        axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        axes[-1].set_xlabel("Seasonal calendar date")
        variable_label = variable_key.upper()
        title = (
            f"PLT {variable_label}: recent observations and earlier model seasonality\n"
            f"Model sampled at 07:30 local; comparisons use ±{window_days} days"
        )
        fig.suptitle(_run_title(title, run_name))
        fig.tight_layout()
        _save_figure(fig, output_directory / f"plt_{variable_key}_seasonal_time_series")

