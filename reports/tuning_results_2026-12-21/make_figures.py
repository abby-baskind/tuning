"""Figures for the Tuning Results write-up (2026-12-21).

Reads the tables that load_metrics.py saved in data/ and writes PNGs to figures/.

    python make_figures.py

Figures
-------
1. cost_by_year.png        Unweighted cost for each continued family, 2005-2007.
2. cost_change_2007.png    Which targets drove the cost increase from 2006 to 2007.
3. plt_nitrate_monthly.png Observed and modeled PLT surface NO3 by month (D13), 2005-2007.
4. d13c6_heatmap.png       2005 nRMSE for the four D13C6 runs next to their two parents.
5. no3_ph_tradeoff.png     2005 surface NO3 nRMSE against bottom pH nRMSE.
6. fixed_spread_costs.png  2005-2007 cost by year: current cost vs fixed-spread cost.

"Unweighted cost" is the mean of the 12 canonical squared nRMSEs, the same number
as in MOBIOContinuations. Lower is better everywhere.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)

# ---- Colors (validated categorical order; text stays in neutral inks) ----
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
OTHER = "#b3b3b3"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})

costs = pd.read_csv(DATA / "costs.csv")
metrics = pd.read_csv(DATA / "metrics.csv", dtype={"Period": str})
canonical = pd.read_csv(DATA / "canonical_components.csv").iloc[:, 0].tolist()
nitrate = pd.read_csv(DATA / "nitrate_pairs.csv", low_memory=False)

SHORT = {"OPTUNA_BIO_CANONICAL_V2_135": "V2_135"}  # shorter label for plots


def short(name):
    return SHORT.get(name, name)


def save(fig, name):
    fig.savefig(FIGURES / name, facecolor="white")
    plt.close(fig)
    print("wrote", FIGURES / name)


# =============================================================================
# 1. Cost by year
# =============================================================================
families = ["D13", "D12", "C6CHL_0607", "C6CHL_0207", "OPTUNA_66", "OPTUNA_76",
            "OPTUNA_BIO_CANONICAL_V2_135"]
annual = costs.loc[~costs["Period"].astype(str).str.contains("-")].copy()
annual["Year"] = annual["Period"].astype(int)

fig, ax = plt.subplots(figsize=(7.5, 4.6))
for color, family in zip(SERIES, families):
    rows = annual.loc[annual["Family"].eq(family)].sort_values("Year")
    ax.plot(rows["Year"], rows["Unweighted cost"], color=color, lw=2, marker="o", ms=6,
            markeredgecolor="white", markeredgewidth=1.5)
    last = rows.iloc[-1]
    # Vertical nudges (points) keep the crowded 2007 labels apart. Edit if the data change.
    nudge = {"C6CHL_0207": 7, "C6CHL_0607": -2, "D12": 4, "D13": -7}.get(family, 0)
    ax.annotate(short(family), (last["Year"], last["Unweighted cost"]), xytext=(8, nudge),
                textcoords="offset points", va="center", fontsize=9, color=TEXT)
ax.set_xticks([2005, 2006, 2007])
ax.set_xlim(2004.85, 2007.55)
ax.set_ylabel("Unweighted cost (lower is better)")
ax.set_title("Cost by year for the continued runs", loc="left", color=TEXT)
save(fig, "cost_by_year.png")

# =============================================================================
# 2. What drove the 2006 -> 2007 cost increase
# =============================================================================
# Cost = mean of 12 squared nRMSEs, so each target adds (nRMSE_2007^2 - nRMSE_2006^2) / 12.
groups = {
    "Surface NO3": ["surface_no3"],
    "Bottom NO3": ["bottom_no3"],
    "Silicate (surface + bottom)": ["surface_si", "bottom_si"],
    "Bottom pH": ["bottom_ph"],
}
runs_2007 = ["D13", "D12", "C6CHL_0607", "C6CHL_0207", "OPTUNA_66", "OPTUNA_76"]
canon = metrics.loc[metrics["component"].isin(canonical)]
rows = []
for family in runs_2007:
    sq = {}
    for year in ("2006", "2007"):
        part = canon.loc[canon["Family"].eq(family) & canon["Period"].eq(year)]
        sq[year] = part.set_index("component")["normalized_rmse"].pow(2)
    change = (sq["2007"] - sq["2006"]) / 12
    row = {"Family": family}
    for label, members in groups.items():
        row[label] = change[members].sum()
    row["All other targets"] = change.drop([c for m in groups.values() for c in m]).sum()
    rows.append(row)
change = pd.DataFrame(rows).set_index("Family")
change.to_csv(DATA / "cost_change_2006_to_2007.csv")

fig, ax = plt.subplots(figsize=(8, 4.2))
y = np.arange(len(change))[::-1]
left_pos = np.zeros(len(change))
left_neg = np.zeros(len(change))
for color, label in zip(SERIES, change.columns):
    values = change[label].to_numpy()
    start = np.where(values >= 0, left_pos, left_neg)
    ax.barh(y, values, left=start, color=color, height=0.6, edgecolor="white", linewidth=2,
            label=label)
    left_pos += np.clip(values, 0, None)
    left_neg += np.clip(values, None, 0)
for yi, total in zip(y, change.sum(axis=1)):
    ax.annotate(f"+{total:.2f}", (left_pos[len(y) - 1 - yi], yi), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color=TEXT)
ax.set_yticks(y, [short(f) for f in change.index])
ax.axvline(0, color=TEXT_2, lw=1)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Change in unweighted cost, 2006 to 2007")
ax.set_title("Nitrate accounts for most of the 2007 cost increase", loc="left", color=TEXT)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=3, fontsize=8.5)
save(fig, "cost_change_2007.png")

# =============================================================================
# 3. PLT surface nitrate by month, observed vs D13
# =============================================================================
plt_no3 = nitrate.loc[nitrate["component"].eq("surface_no3")
                      & nitrate["Run Name"].isin(["D13_2005", "D13_2006", "D13_2007"])].copy()
plt_no3["date"] = pd.to_datetime(plt_no3["date"], format="mixed", utc=True)
plt_no3["month"] = plt_no3["date"].dt.month
monthly = plt_no3.groupby(["year", "month"])[["observation_value", "model_value"]].mean()

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, year in zip(axes, (2005, 2006, 2007)):
    data = monthly.loc[year]
    ax.plot(data.index, data["model_value"], color=SERIES[0], lw=2, label="Model (D13)")
    ax.plot(data.index, data["observation_value"], color=TEXT, lw=0, marker="o", ms=6,
            markeredgecolor="white", markeredgewidth=1.5, label="Observed (PLT)")
    obs = plt_no3.loc[plt_no3["year"].eq(year), "observation_value"]
    ax.set_title(f"{year}   observed mean {obs.mean():.1f}, SD {obs.std(ddof=0):.1f} µM",
                 loc="left", fontsize=9.5, color=TEXT)
    ax.set_xticks([1, 4, 7, 10], ["Jan", "Apr", "Jul", "Oct"])
    ax.set_xlim(0.5, 12.5)
axes[0].set_ylabel("Surface NO3 (µM), monthly mean")
axes[0].legend(loc="upper center", fontsize=8.5)
fig.suptitle("PLT surface nitrate: the 2007 observations stay near zero from February through December",
             x=0.01, ha="left", color=TEXT, fontsize=11)
fig.tight_layout()
save(fig, "plt_nitrate_monthly.png")

# =============================================================================
# 4. D13C6 runs vs their parents, 2005 nRMSE by target
# =============================================================================
order = ["C6CHL_0607", "D13C6_NIT", "D13C6_RECYC", "D13C6_PLANK", "D13C6_CHL", "D13"]
row_labels = {
    "C6CHL_0607": "C6CHL_0607 (parent)",
    "D13C6_NIT": "NIT: nitrogen from D13",
    "D13C6_RECYC": "RECYC: detritus + nitrogen from D13",
    "D13C6_PLANK": "PLANK: growth + grazing from D13",
    "D13C6_CHL": "CHL: all four from D13",
    "D13": "D13 (parent)",
}
targets = ["surface_no3", "bottom_no3", "bottom_ph", "sod", "bottom_oxygen", "surface_ph",
           "surface_oxygen", "surface_nh4", "bottom_nh4", "surface_si", "bottom_si", "secchi_depth"]
labels = {"surface_no3": "Surf NO3", "bottom_no3": "Bot NO3", "bottom_ph": "Bot pH",
          "sod": "Sed O2 flux", "bottom_oxygen": "Bot O2", "surface_ph": "Surf pH",
          "surface_oxygen": "Surf O2", "surface_nh4": "Surf NH4", "bottom_nh4": "Bot NH4",
          "surface_si": "Surf Si", "bottom_si": "Bot Si", "secchi_depth": "Secchi"}
y2005 = canon.loc[canon["Period"].eq("2005") & canon["Family"].isin(order)]
table = y2005.pivot(index="Family", columns="component", values="normalized_rmse").loc[order, targets]
cost_2005 = annual.loc[annual["Year"].eq(2005)].set_index("Family")["Unweighted cost"].loc[order]
table.insert(0, "cost", cost_2005)
labels["cost"] = "Cost"
table.to_csv(DATA / "d13c6_2005_nrmse.csv")

# Color = change from C6CHL_0607 (blue = lower error, red = higher); text = the nRMSE itself.
delta = table - table.loc["C6CHL_0607"]
cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#f2f2f2", "#ec4647"])
limit = np.nanmax(np.abs(delta.to_numpy()))
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.imshow(delta.to_numpy(), cmap=cmap, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
for i in range(table.shape[0]):
    for j in range(table.shape[1]):
        ax.text(j, i, f"{table.iat[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color=TEXT,
                fontweight="bold" if j == 0 else "normal")
ax.set_xticks(range(table.shape[1]), [labels[c] for c in table.columns], rotation=35, ha="right")
ax.set_yticks(range(table.shape[0]), [row_labels[r] for r in table.index])
ax.grid(False)
ax.axvline(0.5, color="white", lw=3)
ax.set_title("D13C6 runs and their parents, 2005 nRMSE\n"
             "Color is the change from C6CHL_0607 (blue = lower error, red = higher). "
             "Every D13C6 run keeps C6CHL_0607's chlorophyll ratios and physics.",
             loc="left", fontsize=9.5, color=TEXT)
save(fig, "d13c6_heatmap.png")

# =============================================================================
# 5. Surface NO3 vs bottom pH in 2005
# =============================================================================
pivot = y2005_all = canon.loc[canon["Period"].eq("2005")].pivot(
    index="Family", columns="component", values="normalized_rmse")
fig, ax = plt.subplots(figsize=(6.8, 5))
groups5 = [
    ("D13C6 runs", [f for f in pivot.index if f.startswith("D13C6")], SERIES[0]),
    ("Parents", ["D13", "C6CHL_0607"], SERIES[1]),
    ("Other continued runs", [f for f in pivot.index if not f.startswith("D13") and f != "C6CHL_0607"], OTHER),
]
for label, members, color in groups5:
    part = pivot.loc[[m for m in members if m in pivot.index]]
    ax.scatter(part["surface_no3"], part["bottom_ph"], s=70, color=color, edgecolor="white",
               linewidth=2, label=label, zorder=3)
    for name, row in part.iterrows():
        offset = (-8, -12) if name == "D13C6_NIT" else (6, 4)  # NIT sits on top of C6CHL_0607
        ax.annotate(short(name).replace("D13C6_", ""), (row["surface_no3"], row["bottom_ph"]),
                    xytext=offset, textcoords="offset points", fontsize=8.5, color=TEXT,
                    ha="right" if name == "D13C6_NIT" else "left")
ax.set_xlabel("Surface NO3 nRMSE (2005)")
ax.set_ylabel("Bottom pH nRMSE (2005)")
ax.set_title("No run gets both nitrate and bottom pH right", loc="left", color=TEXT)
ax.legend(loc="upper right", fontsize=8.5)
save(fig, "no3_ph_tradeoff.png")


# =============================================================================
# 6. Current vs fixed-spread cost, 2005-2007 window
# =============================================================================
# data/fixed_spread_costs.csv comes from roms_tuning.fixed_spread.fixed_spread_costs.
# Fixed spread: every year is scored against the spread of 2005-2007 observations pooled.
fixed = pd.read_csv(DATA / "fixed_spread_costs.csv")
fixed = fixed.loc[fixed["Window"].eq("2005-2007")]
order = [f for f in families if f in set(fixed["Family"])]
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), sharey=True)
for ax, column, title in zip(axes, ["Current cost", "Fixed-spread cost"],
                             ["Current: each year's own spread", "Fixed: 2005-2007 spread for every year"]):
    for i, family in enumerate(order):
        rows = fixed.loc[fixed["Family"].eq(family)].sort_values("Year")
        ax.plot(rows["Year"], rows[column], color=SERIES[families.index(family)], lw=2,
                marker="o", ms=5, label=short(family))
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.set_xticks([2005, 2006, 2007])
axes[0].set_ylabel("Unweighted cost")
axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8.5)
fig.suptitle("Most of the 2007 jump comes from the smaller observed spread", x=0.01, ha="left",
             color=TEXT, fontsize=11)
save(fig, "fixed_spread_costs.png")
