"""Compare the D13C6 process-swap runs with their two parents, D13 and C6CHL_0607.

Used by notebooks/evaluation/D13C6Comparison.ipynb.

The D13C6 runs start from C6CHL_0607 and take whole groups of biology parameters
from D13 (see notebooks/tuning/D13xC6CHLTrials.ipynb and parameter_groups.py).
Every number here comes from the same pairing and nRMSE code as
MOBIOContinuations.ipynb (continuation_periods.py), so the two notebooks agree.

Only cost files are read. They hold every observation-model pair for the 12
canonical targets (with station and date), which is all this comparison needs.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from . import continuation_periods as analysis
from . import continuation_review as review

# ---------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------

PARENTS = ["C6CHL_0607", "D13"]

# Which process groups each trial took from D13. Everything else is C6CHL_0607,
# including the chlorophyll ratios and the advection and mixing settings.
TRIALS = {
    "D13C6_NIT": ["nitrogen"],
    "D13C6_RECYC": ["detritus", "nitrogen"],
    "D13C6_PLANK": ["growth", "grazing"],
    "D13C6_CHL": ["growth", "grazing", "detritus", "nitrogen"],
}

# Order used in every table and figure: one parent, the trials, the other parent.
RUN_ORDER = ["C6CHL_0607", "D13C6_NIT", "D13C6_RECYC", "D13C6_PLANK", "D13C6_CHL", "D13"]

LABELS = {
    "C6CHL_0607": "C6CHL_0607 (parent)",
    "D13C6_NIT": "NIT: nitrogen",
    "D13C6_RECYC": "RECYC: detritus + nitrogen",
    "D13C6_PLANK": "PLANK: growth + grazing",
    "D13C6_CHL": "CHL: all four",
    "D13": "D13 (parent)",
}

# Short names for the 12 canonical targets, in the order shown in tables.
TARGETS = {
    "bottom_ph": "Bot pH", "surface_ph": "Surf pH",
    "surface_no3": "Surf NO3", "bottom_no3": "Bot NO3",
    "bottom_oxygen": "Bot O2", "surface_oxygen": "Surf O2",
    "sod": "Sed O2 flux", "surface_nh4": "Surf NH4", "bottom_nh4": "Bot NH4",
    "surface_si": "Surf Si", "bottom_si": "Bot Si", "secchi_depth": "Secchi",
}

# Colors: validated categorical order. Parents get gray and black so the trials stand out.
COLORS = {
    "C6CHL_0607": "#8c8c8c", "D13": "#191919",
    "D13C6_NIT": "#257de0", "D13C6_RECYC": "#f47230",
    "D13C6_PLANK": "#00b894", "D13C6_CHL": "#6a4ce2",
}
DIVERGING = LinearSegmentedColormap.from_list("better_worse", ["#257de0", "#f2f2f2", "#ec4647"])


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load(paths, master, ledger, specs, validation, families=None, progress=print):
    """Read the cost files for the parents and trials and score them.

    Returns
    -------
    runs     one row per run-year (Family, Year, Run Name, Cost File)
    pairs    every observation-model pair
    metrics  per-target statistics, one table with a Period column ("2005", "2005-2007", ...)
    costs    unweighted cost and bottom pH nRMSE per run and period
    """
    families = families or RUN_ORDER
    runs = review.inventory(master, paths.cost_root, ledger)
    runs = runs.loc[runs["Family"].isin(families) & runs["Cost File"].notna()].copy()
    runs["Station File"] = np.nan  # skip the slow chlorophyll read; not needed here
    runs["Preferred"] = True
    pairs, _status = analysis.load_pairs(runs, paths, specs, validation, progress=progress)
    by_period, costs = analysis.period_results(runs, pairs, specs)
    metrics = pd.concat([table.assign(Period=period) for period, table in by_period.items()],
                        ignore_index=True)
    pairs["date"] = pd.to_datetime(pairs["date"], format="mixed")
    return runs, pairs, metrics, costs


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def target_table(metrics, costs, period="2005", value="normalized_rmse", runs=RUN_ORDER):
    """Runs x targets table of one statistic, with the unweighted cost as the first column."""
    part = metrics.loc[metrics["Period"].eq(period) & metrics["component"].isin(TARGETS)]
    table = part.pivot(index="Family", columns="component", values=value)
    table = table.reindex(index=[r for r in runs if r in table.index], columns=list(TARGETS))
    if value == "normalized_rmse":
        cost = costs.loc[costs["Period"].astype(str).eq(period)].set_index("Family")["Unweighted cost"]
        table.insert(0, "cost", cost.reindex(table.index))
    return table


def additivity(table, base="C6CHL_0607", parts=("D13C6_RECYC", "D13C6_PLANK"), combined="D13C6_CHL"):
    """Do the effects of two swaps add up to the effect of doing both?

    RECYC and PLANK take disjoint groups from D13, and CHL takes the union of both.
    If the groups acted independently, CHL - base would equal (RECYC - base) + (PLANK - base).
    Returns observed and predicted values for CHL and the interaction (observed - predicted).
    Negative interaction = combining the groups does better than the sum of their effects.
    """
    change = table.loc[list(parts)] - table.loc[base]
    predicted = table.loc[base] + change.sum()
    return pd.DataFrame({
        base: table.loc[base], **{p: table.loc[p] for p in parts},
        f"{combined} predicted": predicted, f"{combined} observed": table.loc[combined],
        "interaction": table.loc[combined] - predicted,
    }).T


def physical_units(metrics, component, periods, runs):
    """RMSE and bias in the observation's own units (pH units, µM, ...), by run and period."""
    part = metrics.loc[metrics["component"].eq(component) & metrics["Period"].isin(periods)
                       & metrics["Family"].isin(runs)]
    out = part.pivot_table(index="Family", columns="Period", values=["rmse", "bias"])
    return out.reindex([r for r in runs if r in out.index])


def drift(metrics, component, runs=PARENTS, years=("2005", "2006", "2007")):
    """Observed mean, modeled mean (observed + bias) and bias for each year.

    A bias that grows every year while the observations change less is a sign that the
    model is drifting, rather than responding to one unusual year.
    """
    part = metrics.loc[metrics["component"].eq(component) & metrics["Period"].isin(years)
                       & metrics["Family"].isin(runs)].copy()
    part["model_mean"] = part["mean_observation"] + part["bias"]
    rows = {"Observed mean": part.groupby("Period")["mean_observation"].first()}
    for run in runs:
        own = part.loc[part["Family"].eq(run)].set_index("Period")
        rows[f"{run} modeled mean"] = own["model_mean"]
        rows[f"{run} bias"] = own["bias"]
    return pd.DataFrame(rows).T.reindex(columns=list(years))


def monthly_bias(pairs, component, year=2005, runs=RUN_ORDER):
    """Mean model-minus-observation by calendar month, one column per run."""
    part = pairs.loc[pairs["component"].eq(component) & pairs["year"].eq(year)].copy()
    part["Family"] = part["Run Name"].map(_family_of)
    part = part.loc[part["Family"].isin(runs)]
    part["error"] = part["model_value"] - part["observation_value"]
    table = part.pivot_table(index=part["date"].dt.month, columns="Family", values="error")
    table.index.name = "month"
    return table.reindex(columns=[r for r in runs if r in table.columns])


def station_rmse(pairs, component, year=2005, runs=RUN_ORDER):
    """RMSE at each station, one column per run, stations sorted by number of pairs."""
    part = pairs.loc[pairs["component"].eq(component) & pairs["year"].eq(year)].copy()
    part["Family"] = part["Run Name"].map(_family_of)
    part = part.loc[part["Family"].isin(runs)]
    part["sq"] = (part["model_value"] - part["observation_value"]) ** 2
    table = np.sqrt(part.pivot_table(index="station", columns="Family", values="sq"))
    counts = part.loc[part["Family"].eq(runs[0])].groupby("station").size()
    table = table.reindex(counts.sort_values(ascending=False).index)
    table.insert(0, "pairs", counts)
    return table.reindex(columns=["pairs"] + [r for r in runs if r in table.columns])


def _family_of(run_name):
    """D13_2005 -> D13, C6CHL_0607_2006 -> C6CHL_0607, D13C6_NIT -> D13C6_NIT."""
    return analysis._run_base(run_name)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def change_heatmap(table, base="C6CHL_0607", title=""):
    """Cell text = the value; cell color = change from the base run (blue lower, red higher)."""
    delta = table - table.loc[base]
    limit = np.nanmax(np.abs(delta.to_numpy())) or 1
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(table) + 1.6), layout="constrained")
    ax.imshow(delta.to_numpy(), cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, f"{table.iat[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                    fontweight="bold" if table.columns[j] == "cost" else "normal")
    names = {"cost": "Cost", **TARGETS}
    ax.set_xticks(range(table.shape[1]), [names.get(c, c) for c in table.columns],
                  rotation=35, ha="right")
    ax.set_yticks(range(table.shape[0]), [LABELS.get(r, r) for r in table.index])
    if "cost" in table.columns:
        ax.axvline(0.5, color="white", lw=3)
    ax.set_title(title, loc="left", fontsize=10)
    return fig, ax


def monthly_lines(table, ylabel, title=""):
    """One line per run of monthly mean error. Zero = no bias."""
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    ax.axhline(0, color="#666666", lw=1)
    for run in table.columns:
        parent = run in PARENTS
        ax.plot(table.index, table[run], color=COLORS[run], lw=2.5 if parent else 1.8,
                ls="--" if run == "C6CHL_0607" else "-", marker="o", ms=4, label=LABELS[run])
    ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
    ax.set_xlabel("Month")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    return fig, ax


def station_dots(table, xlabel, title=""):
    """Dot plot of RMSE per station, one row per station, one dot color per run."""
    runs = [c for c in table.columns if c != "pairs"]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(table) + 1.4), layout="constrained")
    y = np.arange(len(table))[::-1]
    for run in runs:
        ax.scatter(table[run], y, s=50 if run in PARENTS else 36, color=COLORS[run],
                   edgecolor="white", linewidth=1.2, zorder=3, label=LABELS[run],
                   marker="s" if run in PARENTS else "o")
    ax.set_yticks(y, [f"{s}  (n={n})" for s, n in zip(table.index, table["pairs"])])
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    return fig, ax


def drift_lines(metrics, component, ylabel, runs=PARENTS, title=""):
    """Modeled and observed annual means for the parents, to show drift over the years."""
    table = drift(metrics, component, runs)
    years = [int(y) for y in table.columns]
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    ax.plot(years, table.loc["Observed mean"], color="#191919", lw=0, marker="o", ms=8,
            label="Observed")
    for run in runs:
        ax.plot(years, table.loc[f"{run} modeled mean"], color=COLORS[run] if run != "D13" else "#257de0",
                lw=2, marker="o", ms=6, ls="--" if run == "C6CHL_0607" else "-", label=f"{run} model")
    ax.set_xticks(years)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, frameon=False)
    return fig, ax


def save(fig, folder, name, dpi=200):
    """Save a figure as PNG in folder (created if needed) and return the path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
    return path
