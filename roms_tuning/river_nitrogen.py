"""Check the nitrogen in the river forcing against Codiga (2020) and the raw NBC samples.

Used by notebooks/evaluation/RiverNitrogenForcing.ipynb (the short version, with figures) and
RiverNitrogenChecks.ipynb (the detailed checks behind it).

The river forcing holds two things added together:
  measured load = river and treatment plant nitrogen, built by D. Ullman from samples
  added load    = atmospheric deposition + urban runoff, the same total every year,
                  split equally over the 19 sources that discharge into the bay
Codiga (2020) has no deposition, so the added load must be removed before comparing. His "runoff from ungauged riparian areas" is all the land
that drains straight to the bay. The river files hold only a few of those streams, and the added urban runoff covers much of the
same land, so compare_years keeps that term apart from the rivers and plants.

Units: loads are tonnes N per year unless a name says otherwise. Concentrations are µM.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

N_GRAMS = 14.007                 # g N per mol
LB_PER_TONNE = 2204.62
SECONDS_PER_DAY = 86400
OUTSIDE_BAY = ["Connecticut River", "Thames River", "Pawcatuck River + Westerly WWTF"]

# Codiga column -> river names used in riverinfo.csv. His Moshassuck and Woonasquatucket
# are one source in the model. Hunt, Hardig, Palmer and East Greenwich + Maskerchugg have
# no direct match (Codiga puts small streams in "UngaugedRunoff").
CODIGA_MATCH = {
    "Taunton River": ["TauntonRiverAndWWTFs"],
    "Blackstone": ["BlackstoneRiverAndWWTFs"],
    "Pawtuxet": ["PawtuxetRiverAndWWTFs"],
    "Ten Mile": ["TenMileRiverAndWWTFs"],
    "Woonasquatucket": ["WoonasquatucketRiverAndWWTF", "MoshassuckRiver"],
    "Fields Point WWTF": ["FieldsPointWWTF"],
    "Fall River WWTF": ["FallRiverWWTF"],
    "Bucklin Point WWTF": ["BucklinPointWWTF"],
    "Newport WWTF": ["NewportWWTF"],
    "East Providence WWTF": ["EastProvidenceWWTF"],
    "Bristol WWTF": ["BristolWWTF"],
    "Somerset WWTF": ["SomersetWWTF"],
    "Warren WWTF": ["WarrenWWTF"],
    "Quonset WWTF": ["QuonsetWWTF"],
    "Jamestown WWTF": ["JamestownWWTF"],
}


def tonnes(million_moles):
    """Million moles N -> tonnes N."""
    return million_moles * N_GRAMS


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_river_file(path, riverinfo, year):
    """Daily flow (m3/s) and NO3, NH4, detritus (µM) for each named source.

    Large rivers enter through several grid cells with the same concentration, so flow is
    summed over the cells. Returns {variable: DataFrame of day x source}.
    """
    names = pd.read_csv(riverinfo)["River Name"].str.strip().to_numpy()
    with xr.open_dataset(path, decode_times=False) as ds:
        # river_time is days since 2005-01-01 at 17:00 UTC (noon EST); drop the time of day.
        days = pd.Timestamp("2005-01-01") + pd.to_timedelta(ds["river_time"].values, unit="D")
        days = pd.DatetimeIndex(days).normalize()
        flow = np.abs(ds["river_transport"].values)
        shape = ds["river_Vshape"].values
        conc = {v: (ds[f"river_{v}"].values * shape[None]).sum(axis=1) for v in ["NO3", "NH4", "SDet"]}
    order = list(dict.fromkeys(names))
    keep = days.year == year
    out = {"flow": pd.DataFrame({n: flow[:, names == n].sum(axis=1) for n in order}, index=days)[keep]}
    for v, values in conc.items():
        out[v] = pd.DataFrame({n: values[:, np.argmax(names == n)] for n in order}, index=days)[keep]
    return out


def load_codiga(path):
    """Codiga's daily total nitrogen loads in kg N/day.

    Codiga_TN.csv was exported from his .mat file, where each daily value is a rate in
    thousands of lb per year. 1000 lb/yr / 2204.62 lb per tonne x 1000 kg / 365.25 days.
    """
    table = pd.read_csv(path, index_col=0).T.astype(float)
    table.index = pd.to_datetime(table.index, format="%d-%b-%Y")
    return table.drop(columns="TotalAllSourcesSummed") / LB_PER_TONNE * 1000 * 1000 / 365.25


def load_nbc(folder, years=range(2005, 2018)):
    """Raw NBC river samples: date, station, NH4 and NO3 (µM). '<x' values become x/2."""
    def number(value):
        text = str(value).strip().replace(",", "")
        try:
            return float(text[1:]) / 2 if text.startswith("<") else float(text)
        except ValueError:
            return np.nan
    frames = []
    for year in years:
        sheet = pd.read_excel(Path(folder) / f"{year} NBC River and Nutrients Data.xlsx", sheet_name=str(year))
        sheet.columns = [str(c).strip() for c in sheet.columns]
        def column(start):
            return next(c for c in sheet.columns if c.startswith(start))
        frames.append(pd.DataFrame({
            "date": pd.to_datetime(sheet[column("Collection Date")], errors="coerce"),
            "station": sheet[column("Station")].astype(str).str.strip(),
            "NH4": sheet[column("NH3")].map(number) / N_GRAMS,
            "NO3": sheet[column("NO3+NO2")].map(number) / N_GRAMS,
        }))
    return pd.concat(frames, ignore_index=True).dropna(subset=["date"])


# ---------------------------------------------------------------------------
# Loads
# ---------------------------------------------------------------------------

def annual_loads(river):
    """Tonnes N per year by source: sum over days of flow x concentration."""
    return pd.DataFrame({
        v: (river["flow"] * river[v]).sum() * SECONDS_PER_DAY / 1000 * N_GRAMS / 1e6
        for v in ["NO3", "NH4", "SDet"]})


def added_concentration(river, added_million_moles, n_sources):
    """µM added to each source: its share of the annual load / its annual flow."""
    annual_flow = river["flow"].sum() * SECONDS_PER_DAY      # m3 per year
    return added_million_moles * 1e6 * 1000 / n_sources / annual_flow


def compare_sources(measured, codiga_year, blackstone_factor=1.14):
    """Measured load in the forcing next to Codiga's, by source (tonnes/yr).

    Codiga scaled the Blackstone up by 1.14 for ungauged area, but the gauge is already
    near the mouth, so (following Ullman) that factor is divided out.
    """
    rows = {}
    for name, columns in CODIGA_MATCH.items():
        reference = codiga_year[columns].sum()
        if name == "Blackstone":
            reference /= blackstone_factor
        rows[name] = {"Forcing": measured[name], "Codiga": reference}
    table = pd.DataFrame(rows).T
    table.loc["All matched sources"] = table.sum()
    table["Difference"] = table["Forcing"] - table["Codiga"]
    table["% difference"] = 100 * (table["Forcing"] / table["Codiga"] - 1)
    return table


def compare_years(measured, codiga, blackstone_factor=1.14):
    """River files next to Codiga for each year, with runoff from ungauged riparian areas kept apart. Any unit, but the same for both.

    measured: total nitrogen by (Year, Source) with the added load removed. codiga: year x Codiga's columns.
    Returns two tables:
      rivers and plants: only the ones that are in both (CODIGA_MATCH)
      direct runoff:     Codiga's runoff from ungauged riparian areas, and the small streams the river files have from that land
    """
    ours = measured.unstack("Source")
    theirs = codiga.copy()
    theirs["BlackstoneRiverAndWWTFs"] /= blackstone_factor           # see compare_sources
    years = ours.index.intersection(theirs.index)
    ours, theirs = ours.loc[years], theirs.loc[years]

    matched = pd.DataFrame({"River files": ours[list(CODIGA_MATCH)].sum(axis=1),
                            "Codiga": theirs[[c for columns in CODIGA_MATCH.values() for c in columns]].sum(axis=1)})
    matched["% difference"] = 100 * (matched["River files"] / matched["Codiga"] - 1)

    # The model joins the East Greenwich plant and Maskerchugg Brook, so take Codiga's value for the plant out
    maskerchugg = ours["East Greenwich WWTF + Maskerchugg"] - theirs["EastGreenwichWWTF"]
    streams = ours[["Hunt River", "Hardig Brook", "Palmer River"]].sum(axis=1) + maskerchugg
    runoff = pd.DataFrame({"Small streams in the river files": streams, "Codiga ungauged riparian areas": theirs["UngaugedRunoff"]})
    return matched, runoff


def nh4_averages(nbc, station_text, windows, statistic="mean"):
    """Average sampled NH4 (µM) at one station over several date windows."""
    rows = nbc.loc[nbc["station"].str.contains(station_text, case=False, regex=False)
                   & ~nbc["station"].str.contains("blank", case=False)].dropna(subset=["NH4"])
    out = {}
    for label, (start, end) in windows.items():
        part = rows.loc[rows["date"].between(start, end), "NH4"]
        out[label] = {"average NH4": part.agg(statistic), "samples": len(part)}
    return pd.DataFrame(out).T


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_sources(table):
    """Paired bars: forcing vs Codiga for each source."""
    rows = table.drop(index="All matched sources").iloc[::-1]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(y + 0.2, rows["Codiga"], 0.38, color="#b3b3b3", label="Codiga (2020)")
    ax.barh(y - 0.2, rows["Forcing"], 0.38, color="#257de0", label="Forcing, added load removed")
    ax.set_yticks(y, rows.index)
    ax.set_xlabel("Total nitrogen (tonnes N per year)")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_filled(river, added, source):
    """NO3, NH4 and detritus through the year with the added load removed."""
    fig, axes = plt.subplots(3, 1, figsize=(8, 5.6), sharex=True)
    for ax, v in zip(axes, ["NO3", "NH4", "SDet"]):
        ax.plot(river[v].index, river[v][source] - added.get(v, 0), color="#257de0", lw=1.6)
        ax.set_ylabel(f"{v} (µM)")
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title(f"{source}, added load removed", loc="left")
    return fig


def split_periods(river, added_conc, codiga, codiga_flow, sources, split, blackstone_factor=1.14):
    """Flow and mean concentration, forcing vs Codiga, before and after sampling began.

    Concentration here is load / flow, so a gap in load is split into a flow part and a
    concentration part. The Blackstone factor applies to flow, so it cancels in concentration.
    """
    rows = []
    for source in sources:
        flow = river["flow"][source]
        load = (flow * (river["NO3"][source] + river["NH4"][source] + river["SDet"][source]
                        - added_conc.loc[source].sum())) * SECONDS_PER_DAY / 1e6 * N_GRAMS       # kg/day
        columns = CODIGA_MATCH[source]
        factor = blackstone_factor if source == "Blackstone" else 1.0
        ref_load, ref_flow = codiga[columns].sum(axis=1) / factor, codiga_flow[columns].sum(axis=1) / factor
        for label, days in [("before", flow.index < split), ("after", flow.index >= split)]:
            when = flow.index[days]
            f, l, rf, rl = flow[when].sum(), load[when].sum(), ref_flow[when].sum(), ref_load[when].sum()
            rows.append({"Source": source, "Period": label, "% load": 100 * (l / rl - 1),
                         "% flow": 100 * (f / rf - 1), "% concentration": 100 * ((l / f) / (rl / rf) - 1),
                         "Forcing µM": l * 1e6 / N_GRAMS / (f * SECONDS_PER_DAY),
                         "Codiga µM": rl * 1e6 / N_GRAMS / (rf * SECONDS_PER_DAY)})
    return pd.DataFrame(rows).set_index(["Source", "Period"])


def load_codiga_flow(folder):
    """Codiga's daily flow (m3/s) from his .mat file (stored as million gallons per day)."""
    from scipy.io import loadmat
    path = next(Path(folder).glob("Task2/DataFiles/Results/*.mat"))
    data = loadmat(path, squeeze_me=True)
    days = pd.Timestamp("2001-01-01") + pd.to_timedelta(data["dn"] - data["dn"][0], unit="D")
    return pd.DataFrame(data["allQflows"].T * 3785.41 / SECONDS_PER_DAY, index=days, columns=data["SourceNames"])


def all_years(years, file_pattern, riverinfo, cache):
    """Annual loads (tonnes) and negative inflow values for every year.

    Reading 18 files from the drive is slow, so both tables are saved in the cache folder.
    Delete the two CSVs to read the files again (for example, if the forcing changes).
    """
    cache = Path(cache)
    load_csv, negative_csv = cache / "annual_loads.csv", cache / "negative_values.csv"
    if not (load_csv.exists() and negative_csv.exists()):
        loads, negatives = [], []
        for year in years:
            river = load_river_file(str(file_pattern).format(year=year), riverinfo, year)
            loads.append(annual_loads(river).rename_axis("Source").assign(Year=year).reset_index())
            for v in ["NO3", "NH4", "SDet"]:
                low = river[v].stack()
                negatives += [{"Date": d, "Source": s, "Variable": v, "µM": x} for (d, s), x in low[low < 0].items()]
        cache.mkdir(parents=True, exist_ok=True)
        pd.concat(loads).to_csv(load_csv, index=False)
        pd.DataFrame(negatives, columns=["Date", "Source", "Variable", "µM"]).to_csv(negative_csv, index=False)
    return pd.read_csv(load_csv).set_index(["Year", "Source"]), pd.read_csv(negative_csv)


def plot_years(table):
    """Total nitrogen by year: rivers and plants vs Codiga, and the full forcing vs its range."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    axes[0].plot(table.index, table["Codiga"], color="#808080", lw=2, marker="o", ms=4, label="Codiga (2020)")
    axes[0].plot(table.index, table["River files"], color="#257de0", lw=2, marker="o", ms=4, label="Forcing, added load removed")
    axes[0].set_title("Rivers and plants that are in both", loc="left")
    axes[1].fill_between(table.index, table["Low"], table["High"], color="#d9d9d9", label="Reference range")
    axes[1].plot(table.index, table["Forcing"], color="#f47230", lw=2, marker="o", ms=4, label="Forcing as used")
    axes[1].set_title("With deposition and urban runoff", loc="left")
    axes[0].set_ylabel("Total nitrogen (tonnes N per year)")
    axes[0].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xticks(range(int(table.index.min()), int(table.index.max()) + 1, 3))
        ax.legend(frameon=False, loc="lower left")
        ax.spines[["top", "right"]].set_visible(False)
    return fig


# ---------------------------------------------------------------------------
# The added load: timing, yearly totals and new river files
# ---------------------------------------------------------------------------

def added_load_timing(years, file_pattern, riverinfo, cache):
    """Percent of the added load that enters in each month (rows are years, columns are months).

    The added concentration is constant, so each source's share of the added load follows its flow.
    The table is saved in the cache folder; delete added_load_timing.csv to read the files again.
    """
    path = Path(cache) / "added_load_timing.csv"
    if not path.exists():
        rows = {}
        for year in years:
            flow = load_river_file(str(file_pattern).format(year=year), riverinfo, year)["flow"]
            flow = flow.drop(columns=OUTSIDE_BAY)
            daily_share = (flow / flow.sum()).mean(axis=1)          # average over the equal-share sources
            rows[year] = 100 * daily_share.groupby(daily_share.index.month).sum()
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).T.rename_axis("Year").to_csv(path)
    table = pd.read_csv(path, index_col=0)
    table.columns = table.columns.astype(int)
    return table


def monthly_rain(path, years):
    """Percent of each year's rain that falls in each month at T.F. Green (rows are years, columns are months)."""
    table = pd.read_csv(path, usecols=["DATE", "PRCP"], parse_dates=["DATE"]).drop_duplicates("DATE").set_index("DATE")
    rain = table["PRCP"].groupby([table.index.year, table.index.month]).sum().unstack()
    return (100 * rain.div(rain.sum(axis=1), axis=0)).loc[list(years)]


def write_river_file(source, target, riverinfo, year, old_added, new_added, n_sources):
    """Copy a river file and replace its added nitrogen load. Nothing else in the file changes.

    old_added, new_added: million mol N per year, for example {"NO3": 14.56, "NH4": 142.4, "SDet": 0}.
    SDet is detritus. The model works out its carbon and phosphorus itself, so river TIC and PO4 stay the same.
    The new load is added the same way as the old one: equal shares and a constant concentration,
    so its timing through the year does not change.
    The original is never edited, and an existing target is never overwritten.
    """
    import shutil
    import netCDF4

    source, target = Path(source), Path(target)
    if target.exists():
        raise FileExistsError(f"{target} already exists; choose another name or move it first.")
    names = pd.read_csv(riverinfo)["River Name"].str.strip().to_numpy()
    river = load_river_file(source, riverinfo, year)

    # Work everything out and check it before a file is made
    changes = {}
    old_added, new_added = dict(old_added), dict(new_added)
    for v in new_added:
        change = added_concentration(river, new_added[v] - old_added[v], n_sources).drop(OUTSIDE_BAY)
        if len(change) != n_sources:
            raise ValueError(f"Expected {n_sources} bay sources, found {len(change)}.")
        before = river[v][change.index]
        if ((before + change < 0) & (before >= 0)).any().any():
            raise ValueError(f"The new {v} would be negative at a source where it is not now.")
        changes[v] = change

    shutil.copyfile(source, target)
    with netCDF4.Dataset(target, "r+") as ds:
        for v, change in changes.items():
            values = ds[f"river_{v}"][:]                            # time x depth x river cell
            for name, amount in change.items():
                values[:, :, names == name] += amount
            ds[f"river_{v}"][:] = values
        def words(load):
            return ", ".join(f"{v} {load[v]:.2f}" for v in load)
        ds.added_load = (f"{words(new_added)} million mol N/yr, equal shares over {n_sources} inflows; "
                         f"replaces {words(old_added)}. Made from {source.name}")
    return target


# Colors in RiverNitrogenForcing.ipynb. Each one means the same thing in every figure:
# gray = rivers and plants, orange = current method, blue = suggested method, green = NO3, violet = NH4, tan = organic nitrogen (detritus).
NO3_COLOR, NH4_COLOR, ORGANIC_COLOR = "#00b894", "#6a4ce2", "#d8c69a"
APPLIED_COLOR, SUGGESTED_COLOR, MEASURED_COLOR = "#f47230", "#257de0", "#8c8c8c"
METHOD_COLORS = {"Current": APPLIED_COLOR, "Suggested": SUGGESTED_COLOR}
RUNOFF_COLORS = {"Current": "#f9b48f", "Suggested": "#93bdf0"}          # lighter shade of each method
MONTHS = list("JFMAMJJASOND")
UNIT = "Million mol N per year"


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def _name(method, methods, start="The added load"):
    """Label for a method: named when both are shown, plain when it is the only one."""
    return f"{method} method" if len(methods) > 1 else start


def save_versions(plot, folder, name, *args, **kwargs):
    """Make a figure for both methods, and one for each method alone, and save all three.

    plot is a function whose first argument is a list of methods. Files go in folder/both, folder/current and
    folder/suggested under the same name. Returns the figure with both methods, to show in the notebook.
    """
    for methods, place in [(["Current"], "current"), (["Suggested"], "suggested"), (["Current", "Suggested"], "both")]:
        fig = plot(methods, *args, **kwargs)
        path = Path(folder) / place
        path.mkdir(parents=True, exist_ok=True)
        fig.savefig(path / f"{name}.png", dpi=200, facecolor="white", bbox_inches="tight")
        if place != "both":
            plt.close(fig)
    return fig


def plot_inputs_by_year(methods, rivers_plants, added):
    """Nitrogen entering the bay each year. One panel per method, with the same axis limits.

    rivers_plants: year x (Rivers, Treatment plants). added: {method: table of part x (NO3, NH4, SDet)}.
    """
    top = 1.05 * (rivers_plants.sum(axis=1).max() + max(t.to_numpy().sum() for t in added.values()))
    fig, axes = plt.subplots(1, len(methods), figsize=(2 + 5.5 * len(methods), 4), sharey=True, squeeze=False)
    for ax, method in zip(axes[0], methods):
        parts = {"Rivers": (rivers_plants["Rivers"], MEASURED_COLOR), "Treatment plants": (rivers_plants["Treatment plants"], "#c9c9c9"),
                 "Added: deposition": (added[method].loc["Deposition"].sum(), METHOD_COLORS[method]),
                 "Added: runoff": (added[method].loc["Runoff"].sum(), RUNOFF_COLORS[method])}
        bottom = np.zeros(len(rivers_plants))
        for label, (values, color) in parts.items():
            values = np.broadcast_to(values, len(bottom))
            ax.bar(rivers_plants.index, values, 0.75, bottom=bottom, color=color, edgecolor="white", lw=0.6, label=label)
            bottom = bottom + values
        ax.set_title(_name(method, methods, ""), loc="left")
        ax.set_xticks(rivers_plants.index[::2], rivers_plants.index[::2], rotation=45)
        ax.set_ylim(0, top)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=9)
        _clean(ax)
    axes[0, 0].set_ylabel("Total nitrogen\n(million mol N per year)")
    return fig


def plot_added_load(methods, added, sources):
    """The added NO3, NH4 and detritus, for deposition, runoff and both together, with the source of each number.

    sources: {"Deposition" or "Runoff": {method: text}}.
    """
    both = len(methods) > 1
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, part in zip(axes, ["Deposition", "Runoff", "Total"]):
        rows = pd.DataFrame({m: added[m].sum() if part == "Total" else added[m].loc[part] for m in methods}).T
        x = np.arange(len(rows))
        ax.bar(x, rows["NH4"], 0.55, color=NH4_COLOR, edgecolor="white", label="NH4")
        ax.bar(x, rows["NO3"], 0.55, bottom=rows["NH4"], color=NO3_COLOR, edgecolor="white", label="NO3")
        if any(added[m]["SDet"].sum() > 0 for m in methods):
            ax.bar(x, rows["SDet"], 0.55, bottom=rows["NH4"] + rows["NO3"], color=ORGANIC_COLOR, label="Organic, as detritus")
        for k, (total, nh4) in enumerate(zip(rows.sum(axis=1), rows["NH4"])):
            ax.text(k, total + 2, f"{total:.0f}\n({100 * nh4 / total:.0f}% NH4)", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x, rows.index if both else [""])
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.set_ylim(0, 185)
        text = "Deposition and runoff together" if part == "Total" else "\n".join(
            (f"{m.upper()}\n" if both else "") + sources[part][m] for m in methods)
        # Part name, then its sources just below it, at the same height in every panel
        height = 1.44 if both else 1.20
        ax.text(0, height, part, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")
        ax.text(0, height - 0.01, text, transform=ax.transAxes, fontsize=8, color="#444444", va="top", linespacing=1.3)
        _clean(ax)
    axes[0].set_ylabel(UNIT)
    axes[1].legend(frameon=False, loc="upper right", fontsize=9)
    fig.subplots_adjust(wspace=0.28)
    return fig


def plot_observations(tables):
    """What each study reports: NO3, NH4 and organic nitrogen, or only a total. One panel per part.

    tables: {title: DataFrame with columns NO3, NH4, Organic, Unsplit, Note}, one row per study.
    """
    sizes = [len(t) for t in tables.values()]
    fig, axes = plt.subplots(len(tables), 1, figsize=(9.5, 1.6 + 0.72 * sum(sizes)), sharex=True, height_ratios=sizes)
    looks = {"NO3": (NO3_COLOR, "NO3"), "NH4": (NH4_COLOR, "NH4"), "Organic": (ORGANIC_COLOR, "Organic nitrogen"),
             "Unsplit": ("#eeeeee", "Total only, split not reported")}
    for ax, (title, table) in zip(axes, tables.items()):
        y = np.arange(len(table))[::-1]
        left = np.zeros(len(table))
        for column, (color, label) in looks.items():
            ax.barh(y, table[column], 0.55, left=left, color=color, label=label, edgecolor="#999999" if column == "Unsplit" else "white", lw=0.8)
            # Write the amount inside each part of the bar
            for k, start, amount in zip(y, left, table[column]):
                if amount > 0 and column != "Unsplit":
                    ax.text(start + amount / 2, k, f"{amount:.0f}", ha="center", va="center", fontsize=9,
                            color="white" if column == "NH4" else "black")
            left += table[column].to_numpy()
        # Write the total, and any note, at the end of the bar
        for k, total, note in zip(y, left, table["Note"]):
            ax.text(total + 0.8, k, f"{total:.0f} total" + (f" ({note})" if note else ""), va="center", fontsize=9)
        ax.set_yticks(y, table.index)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlim(0, 95)
        _clean(ax)
    axes[-1].set_xlabel(UNIT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.05), fontsize=9)
    fig.tight_layout()
    return fig


def plot_load_every_year(methods, rivers_plants, added):
    """NH4, NO3 and detritus entering the bay each year, without the added load and with each method."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, v in zip(axes, ["NH4", "NO3", "SDet"]):
        base = rivers_plants[v]
        ax.plot(base.index, base, color=MEASURED_COLOR, ls="--", lw=2, marker="o", ms=4, zorder=5, label="Rivers and plants only")
        for m in methods:
            ax.plot(base.index, base + added[m][v].sum(), color=METHOD_COLORS[m], lw=2, marker="o", ms=4, label=f"With the {m.lower()} added load" if len(methods) > 1 else "With the added load")
        ax.set_title("Detritus into the bay" if v == "SDet" else f"{v} into the bay", loc="left")
        ax.set_xticks(range(int(base.index.min()), int(base.index.max()) + 1, 3))
        _clean(ax)
    axes[0].set_ylabel(UNIT)
    axes[0].set_ylim(0, 1.05 * max((rivers_plants[v] + t[v].sum()).max() for v in rivers_plants for t in added.values()))
    axes[2].legend(frameon=False, loc="upper right")
    return fig


def plot_reduction(methods, change):
    """Percent fall in NH4 going into the bay. change: {"Rivers and plants only" or method: percent}."""
    names = ["Rivers and plants only", *methods]
    y = np.arange(len(names))[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.7 + 0.65 * len(names)))
    ax.barh(y, [-change[n] for n in names], 0.6, color=[MEASURED_COLOR, *(METHOD_COLORS[m] for m in methods)])
    for k, n in zip(y, names):
        ax.text(-change[n] + 0.7, k, f"{-change[n]:.0f}%", va="center", fontweight="bold")
    ax.set_yticks(y, [names[0], *(f"With the {m.lower()} added load" if len(methods) > 1 else "With the added load" for m in methods)])
    ax.set_xlim(0, 48)
    ax.set_xlabel("Fall in NH4 going into the bay (%)")
    _clean(ax)
    return fig


def plot_by_inflow(methods, rivers_plants, added, n_inflows):
    """Total nitrogen at each inflow: river or plant load, plus its share of the added deposition and runoff."""
    base = rivers_plants.sort_values()
    y = np.arange(len(base))
    top = 1.04 * (base.max() + max(t.to_numpy().sum() for t in added.values()) / n_inflows)
    fig, axes = plt.subplots(1, len(methods), figsize=(3 + 5 * len(methods), 5.6), sharey=True, squeeze=False)
    for ax, method in zip(axes[0], methods):
        deposition, runoff = added[method].sum(axis=1)[["Deposition", "Runoff"]] / n_inflows
        ax.barh(y, base, 0.7, color=MEASURED_COLOR, label="River or plant load")
        ax.barh(y, deposition, 0.7, left=base, color=METHOD_COLORS[method], label=f"Added deposition ({deposition:.1f} each)")
        ax.barh(y, runoff, 0.7, left=base + deposition, color=RUNOFF_COLORS[method], label=f"Added runoff ({runoff:.1f} each)")
        ax.set_yticks(y, base.index)
        ax.set_xlim(0, top)
        ax.set_title(f"{_name(method, methods)}: {deposition + runoff:.1f} at every inflow", loc="left", fontsize=11)
        ax.set_xlabel("Total nitrogen (million mol N per year)")
        ax.legend(frameon=False, loc="lower right", fontsize=9)
        _clean(ax)
    fig.tight_layout()
    return fig


def plot_summer_load(methods, timing, rain, added):
    """Added load that enters in June-September each year (solid), and what it would be if it followed rain (dashed)."""
    summer = [6, 7, 8, 9]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for m in methods:
        total = added[m].to_numpy().sum()
        ax.plot(timing.index, total * timing[summer].sum(axis=1) / 100, color=METHOD_COLORS[m], lw=2, marker="o", ms=4, label=_name(m, methods, "Added load"))
        ax.plot(rain.index, total * rain[summer].sum(axis=1) / 100, color=METHOD_COLORS[m], lw=1.5, ls="--", label=f"{m}, if it followed rain" if len(methods) > 1 else "If it followed rain")
    ax.set_ylabel("Added load in June-September\n(million mol N)")
    ax.set_ylim(0, 80)
    ax.set_xticks(timing.index, timing.index, rotation=45)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    _clean(ax)
    return fig


def plot_by_month(methods, timing, rain, added):
    """Added load by month: average of all years (line), range across years (band), and if it followed rain (dashed)."""
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(8, 4))
    for m in methods:
        total = added[m].to_numpy().sum() / 100
        ax.fill_between(x, total * timing.min(), total * timing.max(), color=METHOD_COLORS[m], alpha=0.16, lw=0)
        ax.plot(x, total * timing.mean(), color=METHOD_COLORS[m], lw=2.5, marker="o", ms=5, label=f"{_name(m, methods, 'Added load')} (shading: lowest to highest year)")
        ax.plot(x, total * rain.mean(), color=METHOD_COLORS[m], lw=1.5, ls="--", label=f"{m}, if it followed rain" if len(methods) > 1 else "If it followed rain")
    ax.set_xticks(x, MONTHS)
    ax.set_ylabel("Added load\n(million mol N per month)")
    ax.set_ylim(0, 1.04 * timing.max().max() * max(t.to_numpy().sum() for t in added.values()) / 100)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(methods), fontsize=9)
    _clean(ax)
    return fig


def plot_codiga_by_year(table):
    """Total nitrogen from the rivers and plants that are in both the river files and Codiga (2020)."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(table.index, table["Codiga"], color="black", lw=2, marker="s", ms=5, label="Codiga (2020)")
    ax.plot(table.index, table["River files"], color=MEASURED_COLOR, lw=2.5, marker="o", ms=6, label="River files")
    for year, value, low in zip(table.index, table["% difference"], table[["River files", "Codiga"]].min(axis=1)):
        ax.annotate(f"{value:+.0f}%".replace("-0%", "0%").replace("+0%", "0%") if abs(value) < 0.5 else f"{value:+.0f}%", (year, low), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=9)
    ax.set_ylabel("Total nitrogen\n(million mol N per year)")
    ax.set_ylim(0, 1.08 * table["Codiga"].max())
    ax.set_xticks(table.index, table.index, rotation=45)
    ax.legend(frameon=False, loc="lower left")
    _clean(ax)
    return fig


def plot_codiga_by_source(table):
    """Average total nitrogen at each river and plant, in the river files and in Codiga (2020)."""
    table = table.sort_values("Codiga")
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8, 5.8))
    ax.barh(y + 0.19, table["Codiga"], 0.36, color="black", label="Codiga (2020)")
    ax.barh(y - 0.19, table["Forcing"], 0.36, color=MEASURED_COLOR, label="River files")
    for k, (_, row) in zip(y, table.iterrows()):
        ax.text(max(row["Codiga"], row["Forcing"]) + 1, k, f"{100 * (row['Forcing'] / row['Codiga'] - 1):+.0f}%".replace("+0%", "0%").replace("-0%", "0%"), va="center", fontsize=9)
    ax.set_yticks(y, table.index)
    ax.set_xlabel("Total nitrogen (million mol N per year)")
    ax.legend(frameon=False, loc="lower right")
    _clean(ax)
    return fig


def plot_direct_runoff(runoff, added_runoff):
    """Nitrogen from land that drains straight to the bay: Codiga next to the river files, averaged over the years.

    runoff: second table from compare_years. added_runoff: total runoff in the added load.
    """
    streams, codiga = runoff.mean()
    fig, ax = plt.subplots(figsize=(8.5, 3))
    ax.barh(1, codiga, 0.55, color="black")
    ax.barh(0, streams, 0.55, color=MEASURED_COLOR)
    ax.barh(0, added_runoff, 0.55, left=streams, color=CODIGA_GROUPS["Ungauged riparian areas"][1], edgecolor="white")
    ax.text(codiga + 1, 1, f"{codiga:.0f}", va="center")
    ax.text(streams / 2, 0, f"{streams:.0f}", ha="center", va="center", fontsize=9, color="white")
    ax.text(0.4, 0.34, "Gray: four small streams that Codiga counts as ungauged riparian areas", va="bottom", fontsize=9, color="#555555")
    ax.text(streams + added_runoff / 2, 0, f"{added_runoff:.0f} (added urban runoff)", ha="center", va="center", fontsize=9)
    ax.text(streams + added_runoff + 1, 0, f"{streams + added_runoff:.0f}", va="center")
    ax.set_yticks([1, 0], ["Codiga (2020)\nungauged riparian areas", "River files\nas used in the model"])
    ax.set_xlabel(UNIT)
    ax.set_xlim(0, 82)
    _clean(ax)
    return fig


# Codiga's 18 sources in nine groups, from the bottom of the bars to the top.
# Blues are rivers (with the plants upstream on them), pinks are plants that discharge to the bay, gold is runoff from ungauged riparian areas.
CODIGA_GROUPS = {
    "Taunton River": (["TauntonRiverAndWWTFs"], "#08306b"),
    "Blackstone River": (["BlackstoneRiverAndWWTFs"], "#2f6ba8"),
    "Pawtuxet River": (["PawtuxetRiverAndWWTFs"], "#7fb0d8"),
    "Other rivers (3)": (["TenMileRiverAndWWTFs", "WoonasquatucketRiverAndWWTF", "MoshassuckRiver"], "#c9dff0"),
    "Fields Point plant": (["FieldsPointWWTF"], "#7a1045"),
    "Fall River plant": (["FallRiverWWTF"], "#b8437f"),
    "Bucklin Point plant": (["BucklinPointWWTF"], "#dd8db5"),
    "Other plants (8)": (["NewportWWTF", "BristolWWTF", "EastProvidenceWWTF", "SomersetWWTF", "WarrenWWTF", "QuonsetWWTF",
                          "EastGreenwichWWTF", "JamestownWWTF"], "#f3d3e2"),
    "Ungauged riparian areas": (["UngaugedRunoff"], "#e0a100"),
}


def codiga_groups(codiga):
    """Codiga's loads added up into the groups above. Every source is in exactly one group."""
    used = [c for columns, _ in CODIGA_GROUPS.values() for c in columns]
    assert sorted(used) == sorted(codiga.columns), "A Codiga source is missing or used twice."
    return pd.DataFrame({name: codiga[columns].sum(axis=1) for name, (columns, _) in CODIGA_GROUPS.items()})


def plot_codiga_over_time(groups):
    """Codiga's sources each year, as amounts (top) and as a percent of that year's total (bottom)."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    share = 100 * groups.div(groups.sum(axis=1), axis=0)
    for ax, table in zip(axes, [groups, share]):
        bottom = np.zeros(len(table))
        for name, (_, color) in CODIGA_GROUPS.items():
            ax.bar(table.index, table[name], 0.8, bottom=bottom, color=color, edgecolor="white", lw=0.7, label=name)
            if ax is axes[1]:
                dark = name in ("Taunton River", "Blackstone River", "Fields Point plant", "Fall River plant")
                for x, low, height in zip(table.index, bottom, table[name]):
                    if height >= 4:
                        ax.text(x, low + height / 2, f"{height:.0f}", ha="center", va="center", fontsize=7.5, color="white" if dark else "black")
            bottom += table[name].to_numpy()
        _clean(ax)
    axes[0].set_title("Amount", loc="left", fontweight="bold")
    axes[0].set_ylabel(UNIT)
    axes[1].set_title("Share of each year's total", loc="left", fontweight="bold")
    axes[1].set_ylabel("Percent")
    axes[1].set_ylim(0, 100)
    axes[1].set_xticks(groups.index, groups.index, rotation=45)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], frameon=False, loc="center left", bbox_to_anchor=(0.91, 0.5))
    return fig
