"""Fixed-spread cost: score every year of an analysis window against the same spread.

The current cost divides each target's RMSE by that year's own observed spread
(standard deviation, combined with the observational error). A year whose observations
vary little, such as 2007 for nitrate, then scores worse for the same model error.

The fixed-spread cost divides each year's RMSE by ONE spread per target, calculated
from the observations of every year in the analysis window pooled together. For the
2005-2007 window, 2005, 2006 and 2007 are all scored against the 2005-2007 spread, so
their costs can be compared directly.

Notes
-----
* For a single-year analysis the two costs are identical.
* The pooled window cost (e.g. the "2005-2007" column) already divides by the pooled
  spread, so it is the same under both methods. Only the per-year costs change.
* Adding a year to a window changes the spread, and so every fixed-spread cost in it.
  Compare fixed-spread costs only within the same window.
* The spread comes from the observations alone (each observation counted once, however
  many runs were paired with it), so it is the same for every run.

Used by notebooks/tuning/MOBIOContinuations.ipynb.
"""
import numpy as np
import pandas as pd

from . import canonical_mo_bio as cmo

# Columns that identify one observation, independent of the run it was paired with.
OBSERVATION_KEY = ["component", "source", "depth", "station", "date", "observation_value"]


def window_spreads(pairs, specs, years):
    """Spread of each canonical target over the given years, pooled.

    Spread = hypot(observed SD, observational error at the pooled mean), the same
    formula as the current cost, but over all the years at once.
    """
    canonical = {spec.component: spec for spec in specs if spec.include_in_total}
    obs = pairs.loc[pairs["component"].isin(canonical) & pairs["year"].isin(years)
                    & np.isfinite(pairs["observation_value"])]
    obs = obs.drop_duplicates(subset=[c for c in OBSERVATION_KEY if c in obs.columns])
    rows = {}
    for component, group in obs.groupby("component"):
        values = group["observation_value"]
        error = cmo.observational_error(canonical[component], values.mean())
        rows[component] = {"observed SD": values.std(ddof=0), "observational error": error,
                           "spread": np.hypot(values.std(ddof=0), error), "observations": len(values)}
    return pd.DataFrame(rows).T


def fixed_spread_costs(period_metrics, pairs, specs, preferred_only=True):
    """Current and fixed-spread cost for every run-year inside every pooled window.

    period_metrics is the first output of continuation_periods.period_results.
    Returns one row per (window, family, year) with:
        Current cost, Fixed-spread cost, Current bottom pH nRMSE, Fixed-spread bottom pH nRMSE,
        Current surface NO3 nRMSE, Fixed-spread surface NO3 nRMSE.
    A family appears in a window only if it was scored in every year of that window.
    """
    canonical = [spec.component for spec in specs if spec.include_in_total]
    windows = [period for period in period_metrics if "-" in period]
    rows = []
    for window in windows:
        start, end = (int(part) for part in window.split("-"))
        years = list(range(start, end + 1))
        spreads = window_spreads(pairs, specs, years)["spread"]
        families = set(period_metrics[window]["Family"])
        for year in years:
            annual = period_metrics.get(str(year))
            if annual is None:
                continue
            annual = annual.loc[annual["Family"].isin(families)
                                & annual["component"].isin(canonical)]
            if preferred_only and "Preferred" in annual:
                annual = annual.loc[annual["Preferred"]]
            for (family, run), group in annual.groupby(["Family", "Run Name"]):
                group = group.set_index("component")
                if set(group.index) != set(canonical) or not group.index.is_unique:
                    continue
                fixed = group["rmse"] / spreads.reindex(group.index)
                rows.append({
                    "Window": window, "Family": family, "Run Name": run, "Year": year,
                    "Current cost": group["normalized_rmse"].pow(2).mean(),
                    "Fixed-spread cost": fixed.pow(2).mean(),
                    "Current bottom pH nRMSE": group.loc["bottom_ph", "normalized_rmse"],
                    "Fixed-spread bottom pH nRMSE": fixed["bottom_ph"],
                    "Current surface NO3 nRMSE": group.loc["surface_no3", "normalized_rmse"],
                    "Fixed-spread surface NO3 nRMSE": fixed["surface_no3"],
                })
    table = pd.DataFrame(rows)
    # Keep only families scored in every year of the window.
    if not table.empty:
        span = table["Window"].map(lambda w: int(w.split("-")[1]) - int(w.split("-")[0]) + 1)
        counts = table.groupby(["Window", "Family"])["Year"].transform("nunique")
        table = table.loc[counts.eq(span)].reset_index(drop=True)
    return table


def side_by_side(table, window, measure="cost"):
    """Family x year table with the current and fixed-spread values next to each other."""
    part = table.loc[table["Window"].eq(window)]
    current, fixed = (f"Current {measure}", f"Fixed-spread {measure}")
    wide = part.pivot(index="Family", columns="Year", values=[current, fixed])
    return wide.sort_values((fixed, wide[fixed].columns.max()))


def year_ratios(table, window):
    """Median ratio of each year's cost to the first year's, under both methods.

    Under the current cost 2007 is about twice 2005 for every run. Under the fixed-spread
    cost the ratio shows how much of that is a real change in model error.
    """
    part = table.loc[table["Window"].eq(window)]
    first = part["Year"].min()
    out = {}
    for column in ["Current cost", "Fixed-spread cost"]:
        wide = part.pivot(index="Family", columns="Year", values=column)
        out[column] = (wide.div(wide[first], axis=0)).median()
    return pd.DataFrame(out).T


def rank_agreement(table, window):
    """Spearman rank correlation, for each year, between the current and fixed-spread costs.

    Close to 1 means the switch only rescales that year; lower means it reorders runs.
    """
    part = table.loc[table["Window"].eq(window)]
    return part.groupby("Year").apply(
        lambda g: g["Current cost"].corr(g["Fixed-spread cost"], method="spearman"),
        include_groups=False).rename("Spearman rank correlation")


def plot_costs(table, window, colors=None):
    """Cost by year for each family: current cost (left) and fixed-spread cost (right).

    Both panels share the y axis, so the change in slope from 2005 to the last year shows
    how much of a year's higher cost comes from that year's observations.
    """
    import matplotlib.pyplot as plt

    part = table.loc[table["Window"].eq(window)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
    for ax, column in zip(axes, ["Current cost", "Fixed-spread cost"]):
        for family, rows in part.groupby("Family"):
            rows = rows.sort_values("Year")
            color = (colors or {}).get(family)
            ax.plot(rows["Year"], rows[column], marker="o", ms=4, lw=1.6, color=color, label=family)
        ax.set_title(column, loc="left", fontsize=10)
        ax.set_xticks(sorted(part["Year"].unique()))
        ax.set_xlabel("Year")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Unweighted cost")
    axes[1].legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle(f"{window} window: spread from {window} pooled (right) vs each year's own (left)",
                 x=0.01, ha="left", fontsize=10)
    return fig, axes
