"""Compare model forcing and observations across years (2005-2022).

Used by notebooks/evaluation/Year2007Forcing.ipynb to ask why 2007 scores worse
than 2005-2006, and which other years are likely to score poorly.

Two separate questions:

1. Scoring. nRMSE = RMSE / hypot(observed SD, observational error). A year whose
   observations vary little gets a high nRMSE even if the model error in µM is the same.
   This needs only the observations, so it can be checked for every year now.

2. Cause. Did something in the forcing (rivers, wind, air temperature, light, tides)
   make 2007 different? Each forcing is summarized by season and compared across years.

Forcing files are the local copies on the MoreBaskind drive (see FORCING_ROOT).
Observation files are the same ones the cost function uses.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

# ---------------------------------------------------------------------------
# File locations
# ---------------------------------------------------------------------------

FORCING_ROOT = Path("/Volumes/MoreBaskind/ModelInputFiles")
RIVER_FILE = ("RIVERS/Hindcast/frc_rivers_osom_grid5_mod11_15level_v3_cosine15_hab_nuts_obs_"
              "{year}_linearprof_updatedDICTAendmember_riveralk.nc")
MET_FILE = "MET/frc_bulk8_point_osom_{year}_ref-2005-01-01_localswrad-modified.nc"
WIND_FILE = "MET/frc_NAM_wind_fields_OSOM_{year}_ref-2005-01-01-modified.nc"
TIDE_FILE = "TIDE/osom_grid5_mod10_tidalforcing_{year}-modified_2.nc"

# Observation files, relative to the project data_root (local_paths.toml).
PLT_SURFACE = "Narragansett Bay Nutrients/PLT_Nutrients_Surface_New.csv"
PLT_BOTTOM = "Narragansett Bay Nutrients/PLT_Nutrients_Bottom_New.csv"
PLT_SILICATE = "Narragansett Bay Nutrients/PLT_Nutrients_Si_New.csv"
CHRP = "Narragansett Bay Nutrients/MERL_CHRP_Nutrients_Data_Processed.csv"
NBFSMN_BOTTOM = "Narragansett Bay Water Quality/NBFSMN_05_19_bottom.csv"

# All forcing files use this reference date for their time axes.
REFERENCE = pd.Timestamp("2005-01-01")

# Box around Narragansett Bay used to average the wind and tide grids.
BAY_BOX = {"lat": (41.45, 41.90), "lon": (-71.50, -71.10)}

# Rivers outside the bay. Everything else in riverinfo.csv flows into the bay.
OUTSIDE_BAY = ("Connecticut River", "Thames River", "Pawcatuck River + Westerly WWTF")

# Observational error used in the nRMSE denominator (same as the cost function).
OBS_ERROR = {"no3": 0.1, "ph": 0.1, "si": 0.1}

SEASONS = {"Winter (JFM)": [1, 2, 3], "Spring (AMJ)": [4, 5, 6],
           "Summer (JAS)": [7, 8, 9], "Fall (OND)": [10, 11, 12]}

# Years already scored, highlighted in figures.
SCORED_YEARS = {2005: "#257de0", 2006: "#00b894", 2007: "#ec4647"}
DIVERGING = LinearSegmentedColormap.from_list("low_high", ["#257de0", "#f2f2f2", "#ec4647"])


# ---------------------------------------------------------------------------
# Forcing: one daily table per year
# ---------------------------------------------------------------------------

def _dates(days):
    """Convert 'days since 2005-01-01' to timestamps."""
    return REFERENCE + pd.to_timedelta(np.asarray(days, dtype=float), unit="D")


def river_groups(riverinfo_file):
    """Label each river source as bay river, bay WWTF, or outside the bay."""
    info = pd.read_csv(riverinfo_file)
    names = info["River Name"].str.strip()
    group = np.where(names.isin(OUTSIDE_BAY), "Outside bay",
                     np.where(names.str.contains("WWTF"), "Bay WWTF", "Bay rivers"))
    return pd.Series(group, index=info.index, name="group")


def river_daily(year, groups, root=FORCING_ROOT):
    """Daily discharge (m3/s) and NO3 / NH4 loads (kmol/day) for each river group.

    Load = |transport| x concentration, where the concentration is averaged over the
    vertical using the river's vertical shape (river_Vshape, which sums to 1).
    Concentrations are mmol/m3, so m3/s x mmol/m3 x 86400 s/day / 1e6 = kmol/day.
    """
    with xr.open_dataset(root / RIVER_FILE.format(year=year), decode_times=False) as ds:
        discharge = np.abs(ds["river_transport"].values)                      # time x river
        shape = ds["river_Vshape"].values                                      # depth x river
        no3 = (ds["river_NO3"].values * shape[None]).sum(axis=1)               # time x river
        nh4 = (ds["river_NH4"].values * shape[None]).sum(axis=1)
        dates = _dates(ds["river_time"].values).normalize()
    frames = []
    for name in ["Bay rivers", "Bay WWTF", "Outside bay"]:
        cols = groups.to_numpy() == name
        frames.append(pd.DataFrame({
            "date": dates,
            f"{name} discharge": discharge[:, cols].sum(axis=1),
            f"{name} NO3 load": (discharge[:, cols] * no3[:, cols]).sum(axis=1) * 86400 / 1e6,
            f"{name} NH4 load": (discharge[:, cols] * nh4[:, cols]).sum(axis=1) * 86400 / 1e6,
        }).groupby("date").mean())
    table = pd.concat(frames, axis=1)
    return table.loc[table.index.year == year]


def met_daily(year, root=FORCING_ROOT):
    """Daily air temperature (C), shortwave (W/m2), rain (mm/day) and pressure (mbar)."""
    with xr.open_dataset(root / MET_FILE.format(year=year), decode_times=False) as ds:
        table = pd.DataFrame({
            "date": _dates(ds["tair_time"].values),
            "Air temperature": ds["Tair"].values,
            "Shortwave": ds["swrad"].values,
            "Rain": ds["rain"].values * 86400,          # kg/m2/s -> mm/day
            "Air pressure": ds["Pair"].values,
        })
    table = table.groupby(table["date"].dt.normalize()).mean(numeric_only=True)
    return table.loc[table.index.year == year]


def wind_daily(year, root=FORCING_ROOT):
    """Daily wind averaged over the bay box: speed, u (east), v (north), and speed cubed.

    Speed cubed is a rough index of wind mixing energy. A northerly (negative v) wind
    is the typical fall-winter direction over the bay.
    """
    with xr.open_dataset(root / WIND_FILE.format(year=year), decode_times=False) as ds:
        lat = ds["wind_lat"].values
        lon = ds["wind_lon"].values
        rows = (lat >= BAY_BOX["lat"][0]) & (lat <= BAY_BOX["lat"][1])
        cols = (lon >= BAY_BOX["lon"][0]) & (lon <= BAY_BOX["lon"][1])
        u = ds["Uwind"].values[:, rows][:, :, cols]
        v = ds["Vwind"].values[:, rows][:, :, cols]
        dates = _dates(ds["wind_time"].values)
    speed = np.hypot(u, v)
    table = pd.DataFrame({
        "date": dates,
        "Wind speed": speed.mean(axis=(1, 2)),
        "Wind u": u.mean(axis=(1, 2)),
        "Wind v": v.mean(axis=(1, 2)),
        "Wind speed cubed": (speed ** 3).mean(axis=(1, 2)),
    })
    table = table.groupby(table["date"].dt.normalize()).mean(numeric_only=True)
    return table.loc[table.index.year == year]


def tide_amplitudes(year, root=FORCING_ROOT):
    """Mean tidal elevation amplitude (m) of each constituent over wet cells in the bay box.

    The tidal files differ between years only through the nodal corrections (the 18.6-year
    lunar cycle), so these change by a few percent at most.
    """
    with xr.open_dataset(root / TIDE_FILE.format(year=year), decode_timedelta=False) as ds:
        names = [str(n.decode() if isinstance(n, bytes) else n).strip()
                 for n in ds["tidal_constituents"].values]
        inside = ((ds["lat_rho"] >= BAY_BOX["lat"][0]) & (ds["lat_rho"] <= BAY_BOX["lat"][1])
                  & (ds["lon_rho"] >= BAY_BOX["lon"][0]) & (ds["lon_rho"] <= BAY_BOX["lon"][1])
                  & (ds["mask_rho"] == 1))
        amp = ds["tide_Eamp"].where(inside).mean(("eta_rho", "xi_rho")).values
    return pd.Series(amp, index=names, name=year)


def load_forcing(years, riverinfo_file, cache=None, root=FORCING_ROOT, progress=print):
    """Daily forcing for every year, plus tidal amplitudes (year x constituent).

    Reading 18 years takes a few minutes; pass cache=<folder> to save CSVs there and
    reuse them next time. Delete the CSVs to force a fresh read.
    """
    if cache is not None:
        daily_file, tide_file = Path(cache) / "forcing_daily.csv", Path(cache) / "tide_amplitudes.csv"
        if daily_file.exists() and tide_file.exists():
            daily = pd.read_csv(daily_file, index_col=0, parse_dates=True)
            tides = pd.read_csv(tide_file, index_col=0)
            if set(years) <= set(daily.index.year):
                return daily, tides
    groups = river_groups(riverinfo_file)
    daily, tides = [], []
    for year in years:
        progress(f"reading {year}")
        daily.append(pd.concat([river_daily(year, groups, root), met_daily(year, root),
                                wind_daily(year, root)], axis=1))
        tides.append(tide_amplitudes(year, root))
    daily = pd.concat(daily)
    daily.index.name = "date"
    tides = pd.DataFrame(tides)
    tides.index.name = "year"
    if cache is not None:
        Path(cache).mkdir(parents=True, exist_ok=True)
        daily.to_csv(daily_file)
        tides.to_csv(tide_file)
    return daily, tides


# How each forcing variable is combined over a season: total-like quantities are summed
# as means (so units stay per day), all others are averaged.
FORCING_VARIABLES = {
    "Bay rivers discharge": "m3/s", "Bay rivers NO3 load": "kmol/day",
    "Bay WWTF NO3 load": "kmol/day", "Outside bay discharge": "m3/s",
    "Air temperature": "C", "Shortwave": "W/m2", "Rain": "mm/day",
    "Wind speed": "m/s", "Wind v": "m/s", "Wind speed cubed": "m3/s3",
}


def seasonal_forcing(daily, variables=FORCING_VARIABLES):
    """Seasonal mean of each forcing variable: rows = year, columns = (variable, season)."""
    frame = daily[list(variables)].copy()
    month_to_season = {m: s for s, months in SEASONS.items() for m in months}
    frame["year"] = frame.index.year
    frame["season"] = frame.index.month.map(month_to_season)
    table = frame.groupby(["year", "season"]).mean().unstack("season")
    return table.reindex(columns=pd.MultiIndex.from_product([list(variables), list(SEASONS)]))


def zscores(table):
    """Standardize each column over the years shown: (value - mean) / SD."""
    return (table - table.mean()) / table.std()


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------

def plt_nutrient(data_root, depth="surface", column="NO3 (uM)"):
    """PLT nutrient observations as date, value (µM)."""
    path = Path(data_root) / (PLT_SURFACE if depth == "surface" else PLT_BOTTOM)
    table = pd.read_csv(path)
    return pd.DataFrame({"date": pd.to_datetime(table["Date"], format="mixed"),
                         "value": pd.to_numeric(table[column], errors="coerce")}).dropna()


def plt_silicate(data_root, depth="surface"):
    """PLT silicate observations as date, value (µM)."""
    table = pd.read_csv(Path(data_root) / PLT_SILICATE)
    column = "Surface Si" if depth == "surface" else "Bottom Si"
    return pd.DataFrame({"date": pd.to_datetime(table["Date"], format="mixed"),
                         "value": pd.to_numeric(table[column], errors="coerce")}).dropna()


def chrp_nitrate(data_root):
    """CHRP (MERL Coastal Hypoxia Research Program) nitrate, all stations, as date, station, value."""
    table = pd.read_csv(Path(data_root) / CHRP)
    return pd.DataFrame({"date": pd.to_datetime(table["Date"], format="mixed"),
                         "station": table["Station"],
                         "value": pd.to_numeric(table["NO3 [mmol m-3]"], errors="coerce")}).dropna()


def nbfsmn_bottom_ph(data_root, stations=None):
    """Daily NBFSMN bottom pH (2005-2019), optionally limited to the scored stations."""
    table = pd.read_csv(Path(data_root) / NBFSMN_BOTTOM, low_memory=False)
    if stations is not None:
        table = table.loc[table["site"].isin(stations)]
    return pd.DataFrame({"date": pd.to_datetime(table["date"], format="mixed"),
                         "station": table["site"],
                         "value": pd.to_numeric(table["pH [NBS]"], errors="coerce")}).dropna()


def yearly_stats(obs, years=None):
    """Per-year count, mean, SD and seasonal means of one observation series.

    SD is what nRMSE divides by, so a low-SD year is a year where the same model error
    scores worse.
    """
    obs = obs.assign(year=obs["date"].dt.year, month=obs["date"].dt.month)
    if years is not None:
        obs = obs.loc[obs["year"].isin(years)]
    grouped = obs.groupby("year")["value"]
    table = pd.DataFrame({"n": grouped.size(), "mean": grouped.mean(), "sd": grouped.std()})
    for season, months in SEASONS.items():
        table[season] = obs.loc[obs["month"].isin(months)].groupby("year")["value"].mean()
    table["Nov-Dec"] = obs.loc[obs["month"].isin([11, 12])].groupby("year")["value"].mean()
    return table


def monthly_means(obs, years=None):
    """Year x month table of monthly mean observations."""
    obs = obs.assign(year=obs["date"].dt.year, month=obs["date"].dt.month)
    if years is not None:
        obs = obs.loc[obs["year"].isin(years)]
    return obs.pivot_table(index="year", columns="month", values="value", aggfunc="mean")


def predicted_nrmse(stats, model_rmse, obs_error=0.1):
    """nRMSE a year would get if the model error (in µM or pH units) stayed at model_rmse.

    Since the model RMSE changed little from 2005 to 2007, this isolates the part of the
    score that comes from the observations alone.
    """
    return model_rmse / np.hypot(stats["sd"], obs_error)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def year_bars(values, ylabel, title="", reference=None, reference_label=""):
    """Bar per year; scored years (2005-2007) colored, others gray."""
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    colors = [SCORED_YEARS.get(int(y), "#b5b5b5") for y in values.index]
    ax.bar(values.index.astype(int), values.to_numpy(), color=colors, width=0.75)
    if reference is not None:
        ax.axhline(reference, color="#333333", lw=1, ls="--")
        ax.text(values.index.max() + 0.6, reference, reference_label, va="center", fontsize=8)
    ax.set_xticks(values.index.astype(int))
    ax.tick_params(axis="x", rotation=60)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def year_month_heatmap(table, label, title="", cmap="viridis", fmt="{:.1f}"):
    """Year x month heatmap with each cell labeled."""
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(table) + 1.4), layout="constrained")
    image = ax.imshow(table.to_numpy(), cmap=cmap, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iat[i, j]
            if np.isfinite(value):
                ax.text(j, i, fmt.format(value), ha="center", va="center", fontsize=7,
                        color="white" if value < np.nanpercentile(table, 60) else "black")
    ax.set_xticks(range(table.shape[1]), [list("JFMAMJJASOND")[m - 1] for m in table.columns])
    ax.set_yticks(range(table.shape[0]), table.index)
    for i, year in enumerate(table.index):
        if year in SCORED_YEARS:
            ax.get_yticklabels()[i].set_color(SCORED_YEARS[year])
            ax.get_yticklabels()[i].set_fontweight("bold")
    fig.colorbar(image, ax=ax, label=label, shrink=0.8)
    ax.set_title(title, loc="left", fontsize=10)
    return fig, ax


def anomaly_heatmap(z, title=""):
    """Year x variable heatmap of z-scores (blue below normal, red above)."""
    labels = [f"{var}\n{season.split()[0]}" if isinstance(z.columns, pd.MultiIndex) else var
              for var, season in (z.columns if isinstance(z.columns, pd.MultiIndex) else [(c, "") for c in z.columns])]
    fig, ax = plt.subplots(figsize=(0.55 * z.shape[1] + 2.5, 0.32 * len(z) + 2.2), layout="constrained")
    image = ax.imshow(z.to_numpy(), cmap=DIVERGING, norm=TwoSlopeNorm(0, -2.5, 2.5), aspect="auto")
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            value = z.iat[i, j]
            if np.isfinite(value) and abs(value) >= 1.5:
                ax.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=6.5)
    ax.set_xticks(range(z.shape[1]), labels, rotation=90, fontsize=7.5)
    ax.set_yticks(range(z.shape[0]), z.index)
    for i, year in enumerate(z.index):
        if year in SCORED_YEARS:
            ax.get_yticklabels()[i].set_color(SCORED_YEARS[year])
            ax.get_yticklabels()[i].set_fontweight("bold")
    fig.colorbar(image, ax=ax, label="z-score (SD from the 2005-2022 mean)", shrink=0.7)
    ax.set_title(title, loc="left", fontsize=10)
    return fig, ax


def monthly_lines(daily, column, ylabel, highlight=(2005, 2006, 2007), title=""):
    """Monthly mean of one daily forcing variable: other years gray, scored years colored."""
    monthly = daily[column].groupby([daily.index.year, daily.index.month]).mean().unstack()
    fig, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    for year, row in monthly.iterrows():
        if year not in highlight:
            ax.plot(row.index, row.to_numpy(), color="#c8c8c8", lw=1)
    ax.plot([], [], color="#c8c8c8", lw=1, label="other years (2008-2022)")
    for year in highlight:
        ax.plot(monthly.columns, monthly.loc[year].to_numpy(), color=SCORED_YEARS[year],
                lw=2.4, marker="o", ms=4, label=str(year))
    ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    return fig, ax


def scatter_years(x, y, xlabel, ylabel, title=""):
    """Scatter of one per-year quantity against another, each point labeled by year."""
    both = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    fig, ax = plt.subplots(figsize=(5.6, 4.4), layout="constrained")
    for year, row in both.iterrows():
        color = SCORED_YEARS.get(int(year), "#8c8c8c")
        ax.scatter(row["x"], row["y"], s=60 if year in SCORED_YEARS else 36, color=color,
                   edgecolor="white", linewidth=1.2, zorder=3)
        ax.annotate(str(int(year))[2:], (row["x"], row["y"]), xytext=(4, 3),
                    textcoords="offset points", fontsize=7.5, color=color)
    rho = both["x"].corr(both["y"], method="spearman")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}  (Spearman ρ = {rho:.2f}, n = {len(both)})", loc="left", fontsize=10)
    ax.grid(alpha=0.25)
    return fig, ax


def save(fig, folder, name, dpi=200):
    """Save a figure as PNG in folder (created if needed) and return the path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
    return path
