"""Inventory, matched validation, and planning for annual ROMS continuations."""

from pathlib import Path
import re
from shutil import copymode
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import xarray as xr

from . import candidate_parameter_utils as cpu
from . import canonical_mo_bio as cmo
from . import cbn006_chlorophyll as chl
from . import independent_validation_core as iv

SHEET = "MO-BIO Year Transitions"
LEDGER_TAG = "MO-BIO-CANONICAL"
YEAR_SUFFIX = re.compile(r"_(20\d{2})$")
PARAMETERS = (*cpu.OPTICS_PARAMETERS, *cpu.SEDIMENT_PARAMETERS, "nl_tnu2_tracer9")


def inventory(master, cost_root, ledger):
    """Link year-suffixed output and explicit continuation ledger entries."""
    root = Path(cost_root)
    files = {}
    names = {}
    for kind, prefix in (("Cost File", ""), ("Station File", "ocean_sta_")):
        for path in sorted(root.glob(f"{prefix}*.nc")):
            if not prefix and path.name.startswith("ocean_"):
                continue
            token = path.stem.removeprefix(prefix)
            match = YEAR_SUFFIX.search(token)
            if match:
                files.setdefault((token[:match.start()], int(match[1])), {})[kind] = path
    for row in master.to_dict("records"):
        if pd.isna(row["Run Name"]):
            continue
        run = str(row["Run Name"]).strip()
        for kind in ("Cost File", "Station File"):
            if pd.isna(row.get(kind)):
                continue
            path = root / str(row[kind]).strip()
            match = YEAR_SUFFIX.search(path.stem)
            if path.is_file():
                year = int(match[1]) if match else cmo._year_from_inventory_row(row)
                base = YEAR_SUFFIX.sub("", run)
                if not match and (base, year) in files and kind in files[(base, year)]:
                    # Prefer the year-tagged historical rerun when both versions exist.
                    continue
                filename_key = (YEAR_SUFFIX.sub("", path.stem.removeprefix("ocean_sta_")), year)
                if filename_key != (base, year) and filename_key in files:
                    files[filename_key].pop(kind, None)
                files.setdefault((base, year), {})[kind] = path
                names.setdefault((base, year), set()).add(run)
    rows = []
    for (base, year), sources in files.items():
        if not sources or "BACKCAST" in base.upper():
            continue
        actual = names.get((base, year), set())
        if len(actual) > 1:
            raise ValueError(f"Multiple inventory names for {base} in {year}: {sorted(actual)}")
        name = next(iter(actual), base if year == 2005 else f"{base}_{year}")
        rows.append({"Family": base, "Year": year, "Run Name": name, **sources})
    result = pd.DataFrame(rows, columns=["Family", "Year", "Run Name", "Cost File", "Station File"])
    active = ledger.loc[ledger["Status"].ne("cancelled")]
    result = result.loc[~result["Run Name"].isin(active.loc[active["Action"].eq("backcast"), "Target Run"])].copy()
    for row in active.loc[active["Action"].eq("continuation")].sort_values("Target Year").to_dict("records"):
        source = result["Run Name"].eq(row["Source Run"]) & result["Year"].eq(row["Source Year"])
        target = result["Run Name"].eq(row["Target Run"]) & result["Year"].eq(row["Target Year"])
        if source.sum() == 1 and target.sum() == 1:
            result.loc[target, "Family"] = result.loc[source, "Family"].iloc[0]
    if result.duplicated(["Family", "Year"]).any():
        raise ValueError("Multiple executed runs share a family and year. Resolve the conflicting ledger or inventory entries.")
    return result.sort_values(["Family", "Year"]).reset_index(drop=True)


def include_uncached_continuations(archive, families, paths, specs, standards, guardrail_limits):
    """Read newly executed family members into the review archive in memory."""
    pending = families.loc[~families["Run Name"].isin(archive["Run Name"])].copy()
    ready = pending.dropna(subset=["Cost File", "Station File"])
    if ready.empty:
        return archive, pending, pd.DataFrame()

    parameter_list = pd.read_csv(paths.optimization_root / "ParameterList copy.csv")
    parameters = parameter_list["Parameter Name"].dropna().astype(str).str.strip().tolist()
    fresh, _, failures = cmo.refresh_canonical_archive(
        ready.assign(**{"_Resolved Model Year": ready["Year"], "_Model Year Source": "output inventory"}),
        cost_root=paths.cost_root,
        parameter_names=parameters,
        specs=specs,
        population_standards=standards,
    )
    fresh = cmo.add_guardrail_diagnostics(fresh, guardrail_limits)
    pending = pending.merge(fresh[["Run Name", "Objective Status", "Parameter Status"]],
                            on="Run Name", how="left", validate="one_to_one")
    combined = pd.concat([archive, fresh], ignore_index=True)
    return combined, pending, failures


def cost_pairs(path, year, specs):
    """Extract every observed/modelled cost-file pair, including diagnostic targets."""
    known = {spec.observation_variable: spec for spec in specs}
    extra = {
        "temp_obs": ("NBFSMN", "Temperature"),
        "salt_obs": ("NBFSMN", "Salinity"),
        "PP_obs": ("Oviatt cross-era", "Primary production"),
        "sed_no3_obs": ("Benthic", "Sediment nitrate flux"),
        "sed_nh4_obs": ("Benthic", "Sediment ammonium flux"),
    }
    frames = []
    with xr.open_dataset(path) as ds:
        for observed in sorted(key for key in ds.data_vars if key.endswith("_obs")):
            spec = known.get(observed)
            model = spec.model_variable if spec else observed.removesuffix("_obs") + "_mod"
            obs = ds[observed]
            source, label = extra.get(observed, ("Cost file", observed.removesuffix("_obs")))
            if spec:
                source = spec.source
                label = re.sub(r"^(CHRP )?(Surface|Bottom) ", "", spec.label)
            values = xr.Dataset({"observation_value": obs, "model_value": ds.get(model, xr.full_like(obs, np.nan, dtype=float))})
            dim_columns = list(obs.dims)
            frame = values.to_dataframe()[["observation_value", "model_value"]].reset_index()
            frame = frame.loc[np.isfinite(frame["observation_value"])].copy()
            if frame.empty:
                continue
            depth = frame["Depth"].astype(str) if "Depth" in frame else ""
            station = next((key for key in ("Site", "Station", "Loc", "NutrientStation") if key in frame), None)
            default = "PLT" if source.startswith("PLT") else "Unspecified"
            dates = next((key for key in ("Date", "DateSi", "DateCHRP", "Week", "Day", "Month") if key in dim_columns), None)
            frame["date"] = pd.NaT
            if dates in {"Day", "Month"}:
                january = pd.Timestamp(year, 1, 1)
                if dates == "Day":
                    frame["date"] = january + pd.to_timedelta(frame[dates] - 1, unit="D")
                else:
                    frame["date"] = pd.to_datetime({"year": year, "month": frame[dates], "day": 1})
            elif dates:
                frame["date"] = pd.to_datetime(frame[dates])
            frame = frame.assign(
                year=year, source=source, target=label, depth=depth,
                station=frame[station].astype(str) if station else default,
                units=obs.attrs.get("units", ""), component="",
            )
            if spec:
                for definition in specs:
                    if definition.observation_variable == observed:
                        mask = frame["depth"].eq(definition.depth or "")
                        frame.loc[mask, "component"] = definition.component
            frames.append(frame[[
                "year", "source", "target", "depth", "station", "date",
                "units", "component", "observation_value", "model_value",
            ]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def add_pooled_nutrient_pairs(pairs, specs, components):
    """Mirror the canonical annual PLT + CHRP population on the raw pairs."""
    pieces = [pairs]
    for supplemental in (spec for spec in specs if spec.pool_into):
        mask = pairs["component"].isin([supplemental.component, supplemental.pool_into])
        selected = pairs.loc[mask].copy()
        # Bottom CHRP stays in its source-specific view.
        selected = selected.loc[selected["depth"].eq("Surface")]
        allowed = components.loc[
            components["component"].eq(supplemental.pool_into)
            & components["status"].eq("calculated")
        ]
        accepted = {
            (row.year, component)
            for row in allowed.itertuples()
            for component in row.pooled_source_components.split("|")
        }
        selected = selected.loc[
            [(year, component) in accepted
             for year, component in zip(selected["year"], selected["component"])]
        ].copy()
        selected["pair_source"] = selected["source"]
        selected["source"] = "PLT + CHRP"
        selected["station"] = selected["pair_source"] + " / " + selected["station"]
        selected["component"] = supplemental.pool_into
        pieces.append(selected)
    return pd.concat(pieces, ignore_index=True)


def independent_pairs(path, year, paths, config, category):
    """Evaluate one independent validation source using the CLI's match rules."""
    file = iv.RunFile(year, Path(path))
    iv.validate_annual_time_axis(file)
    obs_path = lambda key: paths.data_root / config["paths"][key]
    if category == "chlorophyll":
        obs = iv.prepare_chlorophyll_observations(obs_path("chlorophyll_observations"), [year])
        obs = obs.loc[obs["site"].isin(config["nbfsmn_stations"])]
        data = chl.chlorophyll_pairs(file.path, year, obs, config, paths.roms_docs_root)
        return data.assign(year=year, source="NBFSMN chlorophyll", target="Chlorophyll-a", depth="Surface", units="µg L⁻¹")
    stations, _ = iv.resolve_run_stations(file, paths.roms_docs_root)
    zone = config["time"]["local_timezone"]
    if category == "nbc":
        obs = iv.prepare_nbc_observations(obs_path("nbc_observations"), [year], config["atomic_weights"])
        if obs.empty:
            return pd.DataFrame()
        mapping = iv.build_nbc_station_mapping(obs, config["nbc_stations"], stations)
        if (mapping.loc[mapping["match_class"].eq("nearby_proxy"), "horizontal_distance_km"] > 1).any():
            raise ValueError("An NBC proxy station exceeds the 1 km tolerance")
        matched, rejected = iv.match_nbc_observations(
            obs, [file], mapping, iv.NBC_COMPARISONS, zone,
            pd.Timedelta(minutes=config["time"]["nutrient_max_time_difference_minutes"]),
            config["depth"]["below_seabed_tolerance_m"],
            include_chlorophyll_classes=True,
        )
        if not rejected.empty and "variable_label" in rejected:
            unmatched = rejected.loc[rejected["variable_label"].notna()].assign(model_value=np.nan)
            matched = pd.concat([matched, unmatched], ignore_index=True)
        if matched.empty:
            return matched
        return matched.rename(columns={
            "observation_station": "station", "variable_label": "target",
            "observation_time_local": "date", "observation_depth_m": "depth",
        }).assign(source="NBC", component="")
    obs, _ = iv.prepare_carbon_observations(obs_path("plt_carbon_observations"), config["carbon_quality_control"])
    model = iv.extract_plt_carbon_model(
        [file], stations[config["plt"]["model_station_name"]], zone, config["time"]["carbon_sample_time"]
    )
    compared = iv.match_carbon_seasonal_windows(obs, model, config["time"]["carbon_window_days"])
    if compared.empty:
        return compared
    return compared.rename(columns={
        "window_center_date": "date", "depth_label": "depth",
        "model_window_median": "model_value",
    }).assign(year=year, source="PLT carbon cross-era", station="PLT", component="",
              target=compared["variable_key"].map({"dic": "DIC", "ta": "Total alkalinity"}))


def skill_tables(pairs, specs):
    """Calculate annual and pooled metrics directly from matched samples."""
    spec_lookup = {spec.component: spec for spec in specs}
    rows = []
    base = ["source", "target", "units"]
    scopes = [
        ("All samples", []),
        ("Depth", ["depth"]),
        ("Station", ["station"]),
        ("Station and depth", ["station", "depth"]),
    ]
    for scope, breakdown in scopes:
        for pooled in (False, True):
            keys = base + breakdown + ([] if pooled else ["year"])
            for key, group in pairs.groupby(keys, dropna=False, sort=False):
                identity = dict(zip(keys, key))
                result = iv.calculate_metrics(group["model_value"], group["observation_value"])
                paired = group[np.isfinite(group["model_value"]) & np.isfinite(group["observation_value"])]
                denom = result["observation_std"]
                definitions = [spec_lookup.get(key) for key in group["component"].drop_duplicates()]
                if all(definitions) and result["n"]:
                    error_scales = {(spec.error_mode, spec.error_value) for spec in definitions}
                    if len(error_scales) == 1:
                        error = cmo.observational_error(definitions[0], result["mean_observation"])
                        denom = np.hypot(denom, error)
                centered = np.sqrt(max(0, result["rmse"]**2 - result["bias"]**2)) if result["n"] else np.nan
                composition = {}
                if identity["target"] == "Chlorophyll-a" and "chlorophyll1" in paired:
                    total = paired["model_value"].sum()
                    for tracer in ("chlorophyll1", "chlorophyll2"):
                        composition[f"mean_{tracer}"] = paired[tracer].mean()
                        composition[f"share_{tracer}"] = paired[tracer].sum() / total if total > 0 else np.nan
                counts = paired["pair_source"].value_counts() if "pair_source" in paired else {}
                rows.append({
                    **identity, **result, **composition,
                    "paired_by_source": ", ".join(f"{source}: {count}" for source, count in counts.items()), "scope": scope, "period": "Pooled" if pooled else "Annual",
                    "years_available": ", ".join(map(str, sorted(group["year"].unique()))),
                    "years_paired": ", ".join(map(str, sorted(paired["year"].unique()))),
                    "observations": len(group), "coverage": result["n"] / len(group),
                    "centered_rmse": centered, "normalization_denominator": denom,
                    "normalized_rmse": result["rmse"] / denom if denom > 0 else np.nan,
                    "normalized_bias": result["bias"] / denom if denom > 0 else np.nan,
                    "normalized_centered_rmse": centered / denom if denom > 0 else np.nan,
                    "target_x": (
                        np.copysign(centered / denom, paired["model_value"].std(ddof=0) - result["observation_std"])
                        if denom > 0 else np.nan
                    ),
                })
    return pd.DataFrame(rows)


def plan_continuations(sources, executed, archive, ledger, input_roots, overrides=None):
    """Preview restart and input references for each selected latest-year run."""
    if len(sources) != len(set(sources)):
        raise ValueError("Choose each source run once.")
    overrides = overrides or {}
    rows = []
    for name in sources:
        members = executed.loc[executed["Run Name"].eq(name)]
        if len(members) != 1:
            raise ValueError(f"{name}: expected exactly one executed source")
        run = members.iloc[0]
        years = executed.loc[executed["Family"].eq(run["Family"]), "Year"]
        year = int(run["Year"])
        if year != years.max() or pd.isna(run["Station File"]):
            raise ValueError(f"{name}: select the latest year with a station file")
        iv.validate_annual_time_axis(iv.RunFile(year, run["Station File"]))
        prior = ledger.loc[
            ledger["Action"].eq("continuation") & ledger["Source Run"].eq(name)
            & ledger["Source Year"].eq(year) & ledger["Target Year"].eq(year + 1)
            & ledger["Status"].ne("cancelled")
        ]
        if len(prior) > 1:
            raise ValueError(f"{name}: multiple active transitions already exist")
        custom = overrides.get(name, {})
        target = custom.get("Target Run") or (
            prior.iloc[0]["Target Run"] if len(prior) else
            cpu.propose_transition_target_name(name, action="continuation", source_year=year, target_year=year + 1)
        )
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", target) or target in {".", ".."}:
            raise ValueError(f"{name}: invalid target run name {target!r}")
        if target in set(executed["Run Name"]) | set(archive["Run Name"]):
            raise ValueError(f"{target}: target already has an inventory entry or executed output")
        conflicts = ledger.loc[ledger["Target Run"].eq(target)]
        if not conflicts.empty and not (len(prior) and target == prior.iloc[0]["Target Run"]):
            raise ValueError(f"{target}: target already exists in the transition ledger")
        if len(prior) and target != prior.iloc[0]["Target Run"]:
            raise ValueError(f"{name}: an active transition already uses {prior.iloc[0]['Target Run']}")
        with xr.open_dataset(run["Station File"], decode_times=False) as ds:
            attrs = ds.attrs
        paths = {}
        for label, attr in (("Restart", "rst_file"), ("Optics", "bpar_file"), ("Sediment", "biosedpar_file")):
            ref = custom.get(label) or attrs.get(attr, "")
            paths[label] = ref
            local = [Path(root) / Path(ref).name for root in input_roots] if ref else []
            if ref:
                local.insert(0, Path(ref))
            paths[f"{label} local"] = next((str(p) for p in local if p.is_file()), "")
        inherited = archive.loc[archive["Run Name"].eq(name)]
        rows.append({
            "Action": "continuation", "Source Run": name, "Target Run": target,
            "Source Year": year, "Target Year": year + 1,
            "Status": prior.iloc[0]["Status"] if len(prior) else "planned",
            "Notes": LEDGER_TAG, "Already in ledger": bool(len(prior)),
            **paths, "Input action": "Reuse" if paths["Optics"] and paths["Sediment"] else "Locate or recover",
            **{key: inherited.iloc[0].get(key, np.nan) if len(inherited) == 1 else np.nan for key in chl.PARAMETERS},
        })
    plan = pd.DataFrame(rows)
    if not plan.empty and plan["Target Run"].duplicated().any():
        raise ValueError("Multiple selections produce the same target run")
    return plan


def write_ledger(workbook, additions, status_updates, expected_sha):
    """Append approved rows or update named statuses while preserving the workbook."""
    from openpyxl import load_workbook

    workbook = Path(workbook)
    if cpu.file_sha256(workbook) != expected_sha:
        raise RuntimeError("The workbook changed. Reload the plan before saving.")
    book = load_workbook(workbook)
    sheet = book[SHEET]
    columns = {str(cell.value).strip(): cell.column for cell in sheet[1]}
    for row in additions.to_dict("records"):
        index = sheet.max_row + 1
        for key in cpu.TRANSITION_COLUMNS:
            sheet.cell(index, columns[key], row[key])
    targets = {
        str(sheet.cell(index, columns["Target Run"]).value).strip(): index
        for index in range(2, sheet.max_row + 1)
    }
    for target, status in status_updates.items():
        if target not in targets or status not in cpu.TRANSITION_STATUSES:
            raise ValueError(f"Invalid ledger update: {target!r} → {status!r}")
        sheet.cell(targets[target], columns["Status"], status)
    with NamedTemporaryFile(dir=workbook.parent, suffix=".xlsx", delete=False) as handle:
        pending = Path(handle.name)
    try:
        book.save(pending)
        cpu.load_year_transition_plan(pending, sheet_name=SHEET)
        copymode(workbook, pending)
        if cpu.file_sha256(workbook) != expected_sha:
            raise RuntimeError("The workbook changed during preparation. Reload before saving.")
        pending.replace(workbook)
    finally:
        pending.unlink(missing_ok=True)


def recovery_inputs(plan, executed, archive, templates, remote_directory):
    """Recover requested inputs using a compatible template and archived settings."""
    from netCDF4 import Dataset

    advection_codes = {"Upstream3": "U3", "Centered4": "C4", "Akima4": "A4",
                       "HSIMT": "HSIMT", "MPDATA": "MPDATA", "Centered2": "C2"}
    optics, sediments = {}, {}
    for row in plan.to_dict("records"):
        source, target = row["Source Run"], row["Target Run"]
        optics_path, sediment_path = templates[source]
        biology, sediment = Path(optics_path).read_text(), Path(sediment_path).read_text()
        archived = archive.loc[archive["Run Name"].eq(source)]
        if len(archived) != 1:
            raise ValueError(f"{source}: refresh the canonical archive before recovering inputs")
        archived = archived.iloc[0]
        source_path = executed.loc[executed["Run Name"].eq(source), "Station File"].item()
        with Dataset(source_path) as dataset:
            schemes = cmo.parse_tracer_advection(getattr(dataset, "NLM_TADV", ""))
            mixing = {variable: np.asarray(dataset[variable][-15:], dtype=float)
                      for variable in ("Akt_bak", "nl_tnu2")}
        tracer_count = len(cmo.EXPECTED_BIOLOGICAL_TRACERS)
        for index, keyword in enumerate(("Hadvection", "Vadvection")):
            codes = {advection_codes.get(schemes.get(tracer, ("", ""))[index])
                     for tracer in cmo.EXPECTED_BIOLOGICAL_TRACERS}
            if len(codes) != 1 or None in codes:
                raise ValueError(f"{source}: {keyword} is mixed or missing. Recover with the original file or a manual reconstruction.")
            biology = cpu.replace_advection_block(biology, keyword, codes.pop(), tracer_count)
        for keyword, array in (("AKT_BAK", mixing["Akt_bak"]), ("TNU2", mixing["nl_tnu2"])):
            if len(array) != tracer_count or not np.isfinite(array).all() or not np.all(array == array[0]):
                raise ValueError(f"{source}: {keyword} is mixed or missing. Manual reconstruction required.")
            biology = cpu.replace_repeated_tracer_value(biology, keyword, array[0], tracer_count)
        for parameter in [*cpu.OPTICS_PARAMETERS, *cpu.SEDIMENT_PARAMETERS]:
            value = pd.to_numeric(archived.get(parameter), errors="coerce")
            if not np.isfinite(value):
                raise ValueError(f"{source}: missing archived parameter {parameter}")
            if parameter in cpu.OPTICS_PARAMETERS:
                biology = cpu.replace_scalar_parameter(biology, parameter, value)
            else:
                sediment = cpu.replace_indexed_or_scalar_parameter(sediment, parameter, value)
        remote = f"{remote_directory.rstrip('/')}/bio_UMAINE15_sedmodel_{target}.in"
        biology, count = re.subn(r"^(\s*BSEDPARNAM\s*==\s*)[^\s!]+", rf"\g<1>{remote}", biology, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"{source}: expected one active BSEDPARNAM reference")
        optics[target], sediments[target] = biology, sediment
    return optics, sediments


def matched_metric_changes(comparisons, metrics, selection):
    """Add matched deltas for requested source, target, depth, and error metrics."""
    result = comparisons.copy()
    columns = []
    for source, target, depth, metric in selection:
        metric_labels = {
            "rmse": "RMSE", "normalized_rmse": "nRMSE", "centered_rmse": "centered RMSE",
            "mae": "MAE", "absolute_bias": "absolute bias",
        }
        if metric not in metric_labels:
            raise ValueError(f"Choose a lower-is-better change metric from {tuple(metric_labels)}")
        label = f"{source} {target}" + (f" ({depth.lower()})" if depth else "")
        label = f"{label}\n{metric_labels[metric]}"
        scope = "All samples" if depth is None else "Depth"
        rows = (
            metrics.loc[metrics["period"].eq("Annual") & metrics["scope"].eq(scope)
                        & metrics["source"].eq(source) & metrics["target"].eq(target)]
            if not metrics.empty else metrics
        )
        if depth is not None and not rows.empty:
            rows = rows.loc[rows["depth"].eq(depth)]
        if rows.empty:
            continue
        if metric == "absolute_bias":
            values = rows.assign(absolute_bias=rows["bias"].abs())
        else:
            values = rows
        lookup = values.set_index("Run Name")[metric]
        earlier = result["Earlier Run"].map(lookup)
        later = result["Later Run"].map(lookup)
        delta = later - earlier
        if delta.notna().any():
            result[f"Change in {label}"] = delta
            columns.append(label)
    return result, columns


def plot_pooled_targets(metrics, selection, *, label_years=False):
    """Show pooled family scores and muted annual scores on normalized targets."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if metrics.empty:
        return
    if selection is None:
        scope = np.where(metrics["source"].eq("NBC"), "All samples", "Depth")
        available = metrics.loc[metrics["scope"].eq(scope), ["source", "target", "depth"]]
        selection = [
            (source, target, depth if pd.notna(depth) else None)
            for source, target, depth in available.drop_duplicates().itertuples(index=False, name=None)
        ]
    panels = []
    for source, target, depth in selection:
        scope = "All samples" if depth is None else "Depth"
        rows = metrics.loc[metrics["scope"].eq(scope) & metrics["source"].eq(source)
                           & metrics["target"].eq(target)]
        if depth is not None:
            rows = rows.loc[rows["depth"].eq(depth)]
        rows = rows.dropna(subset=["target_x", "normalized_bias"])
        if rows["period"].eq("Pooled").any():
            panels.append((f"{source} · {target}" + (f" · {depth}" if depth else ""), rows))
    if not panels:
        print("No selected targets have defined pooled statistics.")
        return

    families = sorted(set().union(*(set(rows["Family"]) for _, rows in panels)))
    palette = plt.get_cmap("tab20")
    colors = {family: palette(index % palette.N) for index, family in enumerate(families)}
    markers = ("o", "s", "^", "D", "P", "v", "X")
    shapes = {family: markers[index % len(markers)] for index, family in enumerate(families)}
    columns = min(2, len(panels))
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(6 * columns, 5.3 * rows + 1.4), squeeze=False)
    for axis, (title, points) in zip(axes.flat, panels):
        extent = np.abs(points[["target_x", "normalized_bias"]].to_numpy()).max()
        limit = max(1.15, 1.12 * extent)
        for radius in (0.5, 1.0, 2.0, 4.0):
            if radius < limit:
                axis.add_patch(plt.Circle((0, 0), radius, fill=False, color="0.55" if radius == 1 else "0.85",
                                          linewidth=1 if radius == 1 else 0.6))
        axis.axhline(0, color="0.7", linewidth=0.7)
        axis.axvline(0, color="0.7", linewidth=0.7)
        for family, group in points.groupby("Family"):
            annual = group.loc[group["period"].eq("Annual")]
            pooled = group.loc[group["period"].eq("Pooled")]
            axis.scatter(annual["target_x"], annual["normalized_bias"], color=colors[family],
                         marker=shapes[family], alpha=0.24, s=21, linewidths=0, zorder=2)
            if label_years:
                for point in annual.itertuples():
                    axis.annotate(str(int(point.year)), (point.target_x, point.normalized_bias),
                                  xytext=(4, 3), textcoords="offset points", color="0.48", fontsize=7)
            axis.scatter(pooled["target_x"], pooled["normalized_bias"], color=colors[family],
                         marker=shapes[family], s=78, edgecolors="0.2", linewidths=0.7, zorder=3)
        axis.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", title=title,
                 xlabel="Signed normalized centered RMSE", ylabel="Normalized bias")
    for axis in list(axes.flat)[len(panels):]:
        axis.set_visible(False)
    handles = [
        Line2D([], [], marker=shapes[family], markerfacecolor=colors[family],
               markeredgecolor="0.2", linestyle="none", label=family)
        for family in families
    ]
    handles.append(Line2D([], [], marker="o", color="0.55", linestyle="none", alpha=0.35,
                          markersize=4, label="Annual score"))
    fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), fontsize=8)
    fig.tight_layout(rect=(0, min(0.2, 0.055 + 0.004 * len(handles)), 1, 1))
    plt.show()
    plt.close(fig)
