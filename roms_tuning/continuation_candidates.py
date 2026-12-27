"""Rank which runs on the external drive to continue into their next year.

Used by the "Choose which runs to continue" section of MOBIOContinuations.ipynb.
The notebook holds the settings and the decision table; this file holds the steps
that look at files or repeat the same calculation for many runs.

Words used here:
  family  one parameter set, whatever year it is run for (e.g. "D12")
  run     one family in one year (e.g. "D12_2006")
  nRMSE   RMSE divided by observed spread (unitless); above 1 means the model's
          error is larger than the natural spread of the observations
"""

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

# Restart files are named ocean_rst_<family>_<year>.nc
RESTART_NAME = re.compile(r"ocean_rst_(.+)_(20\d{2})\.nc")


# ---------------------------------------------------------------------------
# Step 1: what is on the external drive?
# ---------------------------------------------------------------------------

def find_restart_files(drive_folder):
    """List every restart file on the drive, and the folders that have none.

    The family comes from the restart file name, not the folder name, because
    the two can differ (folder "CB2E1-151" holds family "CB2E1_151").

    Returns (restarts, folders_without_restart):
      restarts                 table with Family, Year, Restart File
      folders_without_restart  list of folder names
    """
    drive_folder = Path(drive_folder)
    if not drive_folder.is_dir():
        raise FileNotFoundError(f"{drive_folder} not found. Is the external drive plugged in?")

    rows = []
    folders_without_restart = []
    for folder in sorted(drive_folder.iterdir()):
        if not folder.is_dir():
            continue
        restart_count = 0
        for path in sorted(folder.glob("ocean_rst_*.nc")):
            match = RESTART_NAME.fullmatch(path.name)
            if match:
                rows.append({"Family": match[1], "Year": int(match[2]), "Restart File": path})
                restart_count += 1
        if restart_count == 0:
            folders_without_restart.append(folder.name)

    restarts = pd.DataFrame(rows, columns=["Family", "Year", "Restart File"])
    # OPTUNA_66 2005 is also in Hindcast-Budget. One copy per family and year is enough.
    restarts = restarts.drop_duplicates(["Family", "Year"], keep="last")
    return restarts.reset_index(drop=True), folders_without_restart


def check_restart(restart_file, year):
    """Say whether a restart file opens and reaches the end of its model year."""
    if pd.isna(restart_file):
        return "not on drive"
    try:
        with xr.open_dataset(restart_file) as dataset:
            last_time = pd.Timestamp(dataset["ocean_time"].values.max())
    except (OSError, ValueError, KeyError):
        return "UNREADABLE"
    # A finished year ends at midnight on January 1 of the next year.
    if last_time < pd.Timestamp(year + 1, 1, 1):
        return f"stops early ({last_time:%Y-%m-%d})"
    return "ok"


def load_restart_list(drive_folder, saved_list):
    """Return the restart files on the drive, even when the drive is unplugged.

    Drive plugged in:  look at the drive, check every file, and update saved_list.
    Drive unplugged:   use saved_list from the last time the drive was checked.

    Returns a table with Family, Year, Restart File, Status, Checked.
    """
    saved_list = Path(saved_list)
    if not Path(drive_folder).is_dir():
        if not saved_list.is_file():
            raise FileNotFoundError(f"Plug in the drive ({drive_folder}). There is no saved list yet.")
        restarts = pd.read_csv(saved_list)
        print(f"{drive_folder} is not plugged in. Using the list saved on {restarts['Checked'].max()}.")
        return restarts

    restarts, folders_without_restart = find_restart_files(drive_folder)
    print("Folders with no restart file (left out):", folders_without_restart)
    restarts["Status"] = [
        check_restart(path, year) for path, year in zip(restarts["Restart File"], restarts["Year"])
    ]
    restarts["Checked"] = f"{pd.Timestamp.now():%Y-%m-%d}"
    restarts["Restart File"] = [Path(path).name for path in restarts["Restart File"]]
    restarts.to_csv(saved_list, index=False)
    return restarts


def find_planned_continuation(family, year, ledger):
    """Return the ledger status of this family's next-year step, or "" if none."""
    for row in ledger.to_dict("records"):
        if row["Action"] != "continuation" or row["Status"] == "cancelled":
            continue
        # The ledger may name the 2005 run "D12_2005" or just "OPTUNA_66".
        source_is_this_run = row["Source Run"] in (family, f"{family}_{year}")
        if source_is_this_run and row["Source Year"] == year:
            return row["Status"]
    return ""


# ---------------------------------------------------------------------------
# Step 2: summarize each run's skill
# ---------------------------------------------------------------------------

def make_skill_table(period_metrics, cost_targets):
    """Put one run per row and one target per column, filled with nRMSE.

    period_metrics  dictionary from continuation_periods.period_results
    cost_targets    component names of the 12 targets in the unweighted cost
    Returns a table indexed by (Family, Year). Pooled periods are left out.
    """
    annual_tables = []
    for period, metrics in period_metrics.items():
        if "-" in period:  # "2005-2006" is a pooled period
            continue
        annual_tables.append(metrics.assign(Year=int(period)))
    annual = pd.concat(annual_tables, ignore_index=True)
    annual = annual.loc[annual["component"].isin(cost_targets)]
    return annual.pivot(index=["Family", "Year"], columns="label", values="normalized_rmse")


def compare_cost_change(cost_by_year, family, year):
    """Compare a family's cost change since last year with the typical change.

    Only families scored in both years set the typical (median) change, so the
    comparison uses the same group of runs in both years.
    Positive means this family got worse by more than the others did.
    """
    change = (cost_by_year[year] - cost_by_year[year - 1]).dropna()
    if family not in change.index:
        return np.nan
    return change.loc[family] - change.median()


def find_most_similar_family(family, skill_2005, continued_families):
    """Find the already-continued family whose 2005 skill looks most like this one.

    Difference = root-mean-square difference in nRMSE over the 12 cost targets.
    Near 0 means the two runs made nearly the same size errors in 2005.
    Returns (name, difference).
    """
    others = skill_2005.loc[skill_2005.index.isin(continued_families)]
    squared_difference = (others - skill_2005.loc[family]) ** 2
    difference = np.sqrt(squared_difference.mean(axis=1, skipna=False)).dropna()
    if difference.empty:
        return "", np.nan
    return difference.idxmin(), difference.min()


# ---------------------------------------------------------------------------
# Step 3: rank the runs by performance and parameter diversity
# ---------------------------------------------------------------------------

def read_parameters(cost_files):
    """Read each family's parameter values from one of its cost files.

    cost_files  Series of file paths, indexed by family
    Returns a table with one row per family and one column per parameter.
    """
    rows = {}
    for family, path in cost_files.items():
        with xr.open_dataset(path) as dataset:
            names = dataset["Parameters"].values.astype(str)
            rows[family] = pd.Series(dataset["param_vals"].values, index=names)
    return pd.DataFrame(rows).T


def measure_parameter_distance(parameters, groups):
    """Measure how different every pair of families is in its parameters.

    1. Scale each parameter from 0 (lowest value in any family) to 1 (highest).
    2. Within each process group, take the root-mean-square difference.
    3. Take the root-mean-square of the group differences.

    Going through groups stops a process with many parameters, such as growth,
    from outweighing one with few, such as chlorophyll.
    Returns a family-by-family table. 0 means identical parameters.
    """
    varies = parameters.nunique() > 1
    varying = parameters.loc[:, varies]
    ungrouped = set(varying.columns) - {name for names in groups.values() for name in names}
    if ungrouped:
        raise ValueError(f"Add these parameters to parameter_groups.py: {sorted(ungrouped)}")
    scaled = (varying - varying.min()) / (varying.max() - varying.min())

    group_squares = []
    for names in groups.values():
        values = scaled[[name for name in names if name in scaled]].to_numpy()
        if values.shape[1] == 0:  # nothing in this group varies
            continue
        difference = values[:, None, :] - values[None, :, :]  # every pair of families
        group_squares.append((difference ** 2).mean(axis=2))
    distance = np.sqrt(np.mean(group_squares, axis=0))
    return pd.DataFrame(distance, index=parameters.index, columns=parameters.index)


def adjust_for_year(values_by_year):
    """Divide each year by its difficulty so different years can be compared.

    Difficulty starts at 1 in the first year. Each later year is multiplied by
    the typical (median) ratio to the year before, using only families that were
    run in both years. Returns (adjusted values, difficulty of each year).
    """
    years = sorted(values_by_year.columns)
    difficulty = pd.Series(1.0, index=years)
    for previous, year in zip(years, years[1:]):
        ratio = (values_by_year[year] / values_by_year[previous]).median()
        difficulty[year] = difficulty[previous] * ratio
    return values_by_year / difficulty, difficulty


def score_performance(measures, weights):
    """Turn several measures into one performance score per family.

    measures  dictionary of tables (families by years, lower is better)
    weights   dictionary of weights with the same names
    For each measure: adjust for year, average the family's years, then score it
    by the fraction of families it beats (1 = best, 0 = worst).
    Returns a table with one score per measure, plus the weighted "Performance".
    """
    scores = {}
    for name in weights:
        adjusted, _ = adjust_for_year(measures[name])
        family_mean = adjusted.mean(axis=1)
        rank = family_mean.rank(method="average")  # 1 = lowest error
        scores[name] = 1 - (rank - 1) / (family_mean.count() - 1)
    scores = pd.DataFrame(scores)
    weight = pd.Series(weights, dtype=float)
    # A family missing any measure gets no score, rather than a misleading one.
    scores["Performance"] = (scores[weight.index] * weight).sum(axis=1, skipna=False) / weight.sum()
    return scores


def rank_next_runs(candidates, distance, covered, performance_weight):
    """Put the candidate steps in one order, from first to run to last.

    candidates          table indexed by family, with "Target year" and "Performance"
    distance            table from measure_parameter_distance
    covered             {year: families already run or planned for that year}
    performance_weight  0 to 1; the rest of the weight goes to diversity

    Diversity is the distance to the most similar family already covering the
    target year, divided by the distance between a typical pair of families, and
    capped at 1. If nobody covers the target year yet, diversity is 1.

    Score = performance^weight * diversity^(1 - weight), so a run has to do
    reasonably well on both. The best-scoring run is picked, counted as covering
    its target year, and the remaining runs are scored again. That is why a
    near-copy of a highly ranked run drops down the list.
    """
    above_diagonal = np.triu_indices(len(distance), k=1)
    typical_distance = np.median(distance.to_numpy()[above_diagonal])
    covered = {year: [name for name in names if name in distance] for year, names in covered.items()}

    remaining = list(candidates.index)
    picked = []
    while remaining:
        options = []
        for family in remaining:
            year = candidates.loc[family, "Target year"]
            performance = candidates.loc[family, "Performance"]
            closest, diversity = "none yet", 1.0
            if covered.get(year):
                to_covered = distance.loc[family, covered[year]]
                closest = to_covered.idxmin()
                diversity = min(1.0, to_covered.min() / typical_distance)
            score = performance ** performance_weight * diversity ** (1 - performance_weight)
            options.append({
                "Family": family, "Score": score, "Diversity": diversity,
                "Most similar run for target year": closest,
            })
        # Equal scores are settled by performance.
        best = max(options, key=lambda row: (row["Score"], candidates.loc[row["Family"], "Performance"]))
        picked.append(best)
        remaining.remove(best["Family"])
        covered.setdefault(candidates.loc[best["Family"], "Target year"], []).append(best["Family"])

    order = pd.DataFrame(picked).set_index("Family")
    order.insert(0, "Rank", range(1, len(order) + 1))
    return order


# ---------------------------------------------------------------------------
# Step 4: figures
# ---------------------------------------------------------------------------

NEW_COLOR = "#257de0"
CONTINUED_COLOR = "#f47230"


def label_points(ax, table, x, y, tilted=False):
    """Write the family name beside each point, or tilted below it.

    Tilted names keep points that sit in a row from writing over each other.
    """
    if tilted:
        style = dict(xytext=(3, -7), rotation=-35, rotation_mode="anchor", va="top")
    else:
        style = dict(xytext=(6, 5))
    for family, row in table.iterrows():
        ax.annotate(family, (row[x], row[y]), textcoords="offset points",
                    ha="left", fontsize=8, color="0.25", **style)
    ax.margins(x=0.12, y=0.18)  # leave room for the names


def plot_2005_comparison(new, continued, top_ranked, figsize=(9, 6)):
    """Plot 2005 cost against 2005 bottom pH for new and already-continued runs.

    Both tables are indexed by family and need columns "Cost" and "Bottom pH nRMSE".
    top_ranked lists the new families to circle and name. Naming all would be cluttered.
    """
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    x, y = "Cost", "Bottom pH nRMSE"
    ax.scatter(continued[x], continued[y], color=CONTINUED_COLOR, marker="s", s=55,
               edgecolor="white", label="Already continued")
    ax.scatter(new[x], new[y], color=NEW_COLOR, marker="o", s=55,
               edgecolor="white", label="New (2005 only)")
    top = new.loc[new.index.isin(top_ranked)]
    ax.scatter(top[x], top[y], facecolor="none", edgecolor="0.15",
               s=150, linewidth=1.3, label="New and ranked near the top")
    label_points(ax, top, x, y, tilted=True)
    ax.set(xlabel="2005 unweighted cost", ylabel="2005 bottom pH nRMSE",
           title="New runs compared with families already continued (lower left is better)")
    ax.grid(alpha=0.2)
    ax.legend()
    return fig, ax


def plot_first_year_against_next(costs_by_year, figsize=(8, 6)):
    """Plot 2005 cost against 2006 cost for every family that has both.

    costs_by_year  table indexed by family with columns 2005 and 2006
    """
    both = costs_by_year[[2005, 2006]].dropna()
    # Spearman asks whether families keep the same order: 1 = same order, 0 = no relation.
    # Correlating the ranks gives Spearman directly.
    rank_correlation = both[2005].rank().corr(both[2006].rank())

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.scatter(both[2005], both[2006], color=CONTINUED_COLOR, marker="s", s=55, edgecolor="white")
    label_points(ax, both, 2005, 2006)
    ax.axline((1.5, 1.5), slope=1, color="0.6", linewidth=1, linestyle="--")
    ax.set(xlabel="2005 unweighted cost", ylabel="2006 unweighted cost",
           title=f"Did 2005 predict 2006? Spearman rank correlation = "
                 f"{rank_correlation:.2f}, n = {len(both)}\n(dashed line: same cost both years)")
    ax.grid(alpha=0.2)
    return fig, ax
