"""Controlled Chl2C inputs and matched diagnostics for the CBN_006 experiments."""

from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
import xarray as xr

from roms_tuning import candidate_parameter_utils as cpu
from roms_tuning import canonical_mo_bio as cmo
from roms_tuning import independent_validation_core as iv

PARAMETERS = ("Chl2cs1_m", "Chl2cs2_m")
SOURCE_RUN = "CBN_006"
SEDIMENT_FILENAME = f"bio_UMAINE15_sedmodel_{SOURCE_RUN}.in"
PAIR_KEYS = ["component", "station", "date", "observation_value"]
# Loc uses the one-based sediment-station order in cost_function_v2.ipynb.
SEDIMENT_STATIONS = {1: "GI", 2: "GO", 3: "GM", 4: "CON"}


def experiment_inputs(experiments, source_directory):
    """Clone the actual CBN_006 inputs, retaining the remote sediment directory."""
    source_directory = Path(source_directory)
    optics = (source_directory / f"bio_UMAINE15_sediment_optics_{SOURCE_RUN}.in").read_text()
    sediment = (source_directory / SEDIMENT_FILENAME).read_text()
    if tuple(cpu.read_template_parameter(optics, key) for key in PARAMETERS) != (0.02, 0.04):
        raise ValueError("Expected CBN_006 Chl2C values of 0.02 / 0.04")
    pattern = rf"^(\s*BSEDPARNAM\s*==\s*[^\s!]*?){re.escape(SEDIMENT_FILENAME)}(?=\s|!|$)"
    names = experiments["Run Name"]
    if names.duplicated().any():
        raise ValueError("Experiment run names must be unique")

    optics_inputs, sediment_inputs = {}, {}
    for name, small, diatom in experiments[["Run Name", *PARAMETERS]].itertuples(index=False, name=None):
        values = (small, diatom)
        if not all(np.isfinite(value) and 0 < value <= 0.08 for value in values):
            raise ValueError(f"{name}: Chl2C values must be positive and at most 0.08")
        if (
            name != f"C6CHL_{small * 100:02.0f}{diatom * 100:02.0f}"
            or not all(np.isclose(value * 100, round(value * 100)) for value in values)
        ):
            raise ValueError(f"{name}: use C6CHL_ followed by the two Chl2C values in hundredths")
        text, count = re.subn(
            pattern, rf"\g<1>bio_UMAINE15_sedmodel_{name}.in", optics, flags=re.MULTILINE
        )
        if count != 1:
            raise ValueError("Expected one CBN_006 sediment pointer in the source optics file")
        for parameter, value in zip(PARAMETERS, values):
            text = cpu.replace_scalar_parameter(text, parameter, value)
        optics_inputs[name] = text
        sediment_inputs[name] = sediment
    return optics_inputs, sediment_inputs


def cost_pairs(path, year, specs):
    """Read canonical cost pairs with station and observation time coordinates."""
    with xr.open_dataset(path) as dataset:
        pieces = []
        for spec in specs:
            values = dataset[[spec.model_variable, spec.observation_variable]]
            if spec.depth is not None:
                values = values.isel(Depth=0 if spec.depth == "Surface" else 1, drop=True)
            frame = values.to_dataframe().reset_index().rename(columns={
                spec.model_variable: "model_value",
                spec.observation_variable: "observation_value",
            })
            frame["station"] = "PLT"
            if "Site" in frame:
                frame["station"] = frame["Site"]
                frame["date"] = pd.Timestamp(year, 1, 1) + pd.to_timedelta(frame["Day"] - 1, unit="D")
            elif "Loc" in frame:
                frame["station"] = frame["Loc"].map(SEDIMENT_STATIONS).fillna(
                    "Location " + frame["Loc"].astype(str)
                )
                frame["date"] = pd.to_datetime({"year": year, "month": frame["Month"], "day": 1})
            else:
                date_column = next(key for key in ("Date", "DateSi", "Week") if key in frame)
                frame["date"] = pd.to_datetime(frame[date_column])
            frame["component"] = spec.component
            pieces.append(frame[PAIR_KEYS + ["model_value"]])
    return pd.concat(pieces, ignore_index=True).loc[lambda frame: np.isfinite(frame["observation_value"])]


def chlorophyll_pairs(path, year, observations, config, station_root):
    """Match total and class-resolved daily surface output to independent observations."""
    run_file = iv.RunFile(year, path)
    iv.validate_annual_time_axis(run_file)
    stations, _ = iv.resolve_run_stations(run_file, station_root)
    mapping = {site: stations[name] for site, name in config["nbfsmn_stations"].items()}
    daily = iv.extract_daily_model_chlorophyll(
        [run_file], mapping, config["time"]["local_timezone"], include_classes=True
    )
    pairs = observations.merge(daily, on=["site", "date"], how="left", validate="one_to_one")
    value_columns = ["model_value", "chlorophyll1", "chlorophyll2"]
    pairs.loc[~pairs["complete_local_day"].eq(True), value_columns] = np.nan
    pairs["component"] = "surface_chlorophyll"
    return pairs.rename(columns={"site": "station"})[PAIR_KEYS + value_columns]


def comparison_metrics(pairs, specs):
    """Calculate pooled and station metrics on common finite pairs per component."""
    specs = {spec.component: spec for spec in specs}
    coverage, metrics, common = [], [], []
    for component, data in pairs.groupby("component", sort=False):
        eligible = data[np.isfinite(data["model_value"])]
        sample_counts = eligible.groupby(PAIR_KEYS)["Run Name"].nunique()
        keys = sample_counts[sample_counts.eq(data["Run Name"].nunique())].reset_index()[PAIR_KEYS]
        matched = eligible.merge(keys, on=PAIR_KEYS, validate="many_to_one")
        common.append(matched)
        for name, run in data.groupby("Run Name", sort=False):
            run_pairs = matched.loc[matched["Run Name"].eq(name)]
            for station in ["All stations", *sorted(run["station"].unique())]:
                observed = run if station == "All stations" else run.loc[run["station"].eq(station)]
                group = run_pairs if station == "All stations" else run_pairs.loc[run_pairs["station"].eq(station)]
                identity = {"Run Name": name, "component": component, "station": station}
                coverage.append({
                    **identity,
                    "observations": len(observed),
                    "available_pairs": int(np.isfinite(observed["model_value"]).sum()),
                    "common_pairs": len(group),
                })
                result = iv.calculate_metrics(group["model_value"], group["observation_value"])
                centered = np.sqrt(max(0.0, result["rmse"]**2 - result["bias"]**2)) if len(group) else np.nan
                denominator = result["observation_std"]
                if component in specs:
                    canonical = cmo.calculate_component(
                        group["model_value"], group["observation_value"], specs[component]
                    )
                    denominator = np.sqrt(canonical["normalization_variance"])
                result.update(
                    identity,
                    centered_rmse=centered,
                    normalization_denominator=denominator,
                    normalized_rmse=result["rmse"] / denominator if denominator > 0 else np.nan,
                    normalized_bias=result["bias"] / denominator if denominator > 0 else np.nan,
                    normalized_centered_rmse=centered / denominator if denominator > 0 else np.nan,
                )
                if component == "surface_chlorophyll":
                    total = group["model_value"].sum()
                    for tracer in ("chlorophyll1", "chlorophyll2"):
                        result[f"mean_{tracer}"] = group[tracer].mean()
                        result[f"share_{tracer}"] = group[tracer].sum() / total if total > 0 else np.nan
                metrics.append(result)
    return pd.DataFrame(metrics), pd.DataFrame(coverage), pd.concat(common, ignore_index=True)

def draw_heatmap(axis, values, title, *, compare_across_columns=False, signed=False):
    """Annotate raw values and color by comparable RMSE rank range or signed bias."""
    raw = values.to_numpy(dtype=float)
    if signed:
        finite = np.abs(raw[np.isfinite(raw)])
        limit = finite.max() if finite.size and finite.max() > 0 else 1.0
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        colors = LinearSegmentedColormap.from_list("signed_bias", ["#2166ac", "white", "#b65114"])
        shaded = raw
    else:
        norm = None
        colors = LinearSegmentedColormap.from_list("rmse", ["#429865", "#fff8d5", "#d95d54"])
        grouped = values.T if compare_across_columns else values
        low, high = grouped.min(), grouped.max()
        spread = high - low
        scaled = grouped.subtract(low).divide(spread.where(spread.ne(0)))
        scaled = scaled.mask(grouped.notna() & spread.eq(0), 0.5)
        shaded = (scaled.T if compare_across_columns else scaled).to_numpy()
    colors.set_bad("#e4e7eb")
    image = axis.imshow(shaded, cmap=colors, norm=norm, aspect="auto",
                        **({} if signed else {"vmin": 0, "vmax": 1}))
    axis.set_xticks(range(len(values.columns)), values.columns, rotation=45, ha="right")
    axis.set_yticks(range(len(values.index)), values.index)
    axis.set_title(title)
    for (row, col), value in np.ndenumerate(raw):
        label = (f"{value:+.3g}" if signed else f"{value:.3g}") if np.isfinite(value) else "—"
        tone = image.norm(shaded[row, col])
        color = "white" if signed and np.isfinite(value) and abs(tone - 0.5) > 0.33 else "#171717"
        axis.text(col, row, label, ha="center", va="center", color=color, fontsize=8)
    return image
