"""Ledger-scoped run families and annual and pooled continuation statistics."""

from pathlib import Path
import re

import numpy as np
import pandas as pd

from . import canonical_mo_bio as cmo
from . import continuation_review as review
from . import independent_validation_core as iv

YEAR_TAG = re.compile(r"_(20\d{2})(?:_OLD)?$")
CLASSES = ("chlorophyll1", "chlorophyll2")


def _run_base(name):
    return YEAR_TAG.sub("", name)


def ledger_inventory(master, ledger, cost_root):
    """Find recorded continuation chains and their locally available variants."""
    root = Path(cost_root)
    transitions = ledger.loc[ledger["Action"].eq("continuation") & ledger["Status"].ne("cancelled")]
    names, families = {}, {}
    for row in transitions.sort_values("Source Year").to_dict("records"):
        source, target = row["Source Run"], row["Target Run"]
        family = families.get(source, _run_base(source))
        families.update({source: family, target: family})
        names.update({source: row["Source Year"], target: row["Target Year"]})

    allowed = {
        (_run_base(name), year): families[name] for name, year in names.items()
    }
    records = {}
    claimed = set()
    columns = ["Family", "Year", "Run Name", "Cost File", "Station File"]
    for row in master.dropna(subset=["Run Name"]).to_dict("records"):
        name = str(row["Run Name"]).strip()
        match = YEAR_TAG.search(name)
        year = names.get(name, int(match[1]) if match else cmo._year_from_inventory_row(row))
        family = families.get(name, allowed.get((_run_base(name), year)))
        if family is None:
            continue
        files = {
            kind: root / str(row[kind]).strip()
            for kind in columns[-2:] if pd.notna(row.get(kind))
        }
        records[name] = {"Family": family, "Year": year, "Run Name": name,
                         **{kind: path for kind, path in files.items() if path.is_file()}}
        claimed.update(path.resolve() for path in files.values() if path.is_file())

    for name, year in names.items():
        records.setdefault(name, {"Family": families[name], "Year": year, "Run Name": name})
        for kind, prefix in (("Cost File", ""), ("Station File", "ocean_sta_")):
            candidates = [root / f"{prefix}{name}.nc"]
            if not YEAR_TAG.search(name):
                candidates.append(root / f"{prefix}{name}_{year}.nc")
            if kind not in records[name]:
                for path in candidates:
                    if path.is_file() and path.resolve() not in claimed:
                        records[name][kind] = path
                        claimed.add(path.resolve())
                        break

    for kind, prefix in (("Cost File", ""), ("Station File", "ocean_sta_")):
        for path in sorted(root.glob(f"{prefix}*.nc")):
            if (not prefix and path.name.startswith("ocean_")) or path.resolve() in claimed:
                continue
            name = path.stem.removeprefix(prefix)
            tag = YEAR_TAG.search(name)
            year = int(tag[1]) if tag else 2005
            family = allowed.get((_run_base(name), year))
            if family is not None:
                record = records.setdefault(name, {"Family": family, "Year": year, "Run Name": name})
                record.setdefault(kind, path)

    availability = pd.DataFrame(records.values(), columns=columns)
    available = availability.loc[availability[columns[-2:]].notna().any(axis=1)].copy()
    valid_families = available.loc[available["Year"].gt(2005), "Family"]
    available = available.loc[available["Family"].isin(valid_families)].copy()
    exact_suffix = [name.endswith(f"_{year}") for name, year in zip(available["Run Name"], available["Year"])]
    available["_exact"] = exact_suffix
    available["_ledger"] = available["Run Name"].isin(names)
    available = available.sort_values(
        ["Family", "Year", "_exact", "_ledger", "Run Name"], ascending=[True, True, False, False, True]
    )
    available["Preferred"] = ~available.duplicated(["Family", "Year"])
    return available[columns + ["Preferred"]].reset_index(drop=True)


def load_pairs(runs, paths, specs, config, *, progress=None):
    """Load each annual run's observed pairs and daily surface chlorophyll."""
    parts, status = [], []
    years = sorted(runs["Year"].unique())
    observations = {}
    if years:
        obs_file = paths.data_root / config["paths"]["chlorophyll_observations"]
        surface = iv.prepare_chlorophyll_observations(obs_file, years)
        surface = surface.loc[surface["site"].isin(config["nbfsmn_stations"])]
        observations = dict(tuple(surface.groupby(surface["date"].dt.year)))
    for index, row in enumerate(runs.to_dict("records"), start=1):
        if progress is not None:
            progress(f"[{index}/{len(runs)}] {row['Run Name']}")
        year = int(row["Year"])
        for kind in ("Cost File", "Station File"):
            path = row[kind]
            message = "Missing file"
            if pd.notna(path):
                try:
                    if kind == "Cost File":
                        data = review.cost_pairs(path, year, specs)
                    else:
                        if year not in observations:
                            status.append({"Run Name": row["Run Name"], "Year": year, "File": kind,
                                           "Status": "No surface chlorophyll observations"})
                            continue
                        data = review.chl.chlorophyll_pairs(path, year, observations[year], config, paths.roms_docs_root)
                        data = data.assign(year=year, source="NBFSMN chlorophyll", target="Chlorophyll-a",
                                           depth="Surface", units="µg L⁻¹")
                    message = "Available" if len(data) else "No matched observations"
                    if len(data):
                        parts.append(data.assign(**{"Run Name": row["Run Name"]}))
                except (OSError, ValueError, KeyError, IndexError) as error:
                    message = str(error)
            status.append({"Run Name": row["Run Name"], "Year": year, "File": kind, "Status": message})
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(), pd.DataFrame(status))


def summarize_pairs(pairs, specs):
    """Recalculate each target's metrics from its finite observation–model pairs."""
    definitions = {spec.component: spec for spec in specs}
    rows = []
    for (source, depth, target, units), group in pairs.groupby(
        ["source", "depth", "target", "units"], sort=False, dropna=False
    ):
        component = group["component"].iloc[0]
        spec = definitions.get(component)
        if not component and source == "CHRP":
            # Bottom CHRP diagnostics can use the same observational error as surface CHRP.
            surface = next((item for item in specs if item.source == source
                            and item.label.removeprefix("CHRP Surface ") == target), None)
            if surface:
                spec = surface
                component = surface.component.replace("surface", "bottom")
        result = iv.calculate_metrics(group["model_value"], group["observation_value"])
        valid = np.isfinite(group["model_value"]) & np.isfinite(group["observation_value"])
        paired = group.loc[valid]
        denominator = result["observation_std"]
        if spec and result["n"]:
            denominator = np.hypot(denominator, cmo.observational_error(spec, result["mean_observation"]))
        centered = np.sqrt(max(0, result["rmse"] ** 2 - result["bias"] ** 2)) if result["n"] else np.nan
        scale = denominator if denominator > 0 else np.nan
        sign = -1 if paired["model_value"].std(ddof=0) < result["observation_std"] else 1
        display_target = "Silicate" if target == "Si" else target
        label = " ".join(part for part in ("CHRP" if source == "CHRP" else "", depth, display_target) if part)
        row = {
            **result, "source": source, "depth": depth, "target": target, "label": label,
            "units": units, "component": component, "observations": len(group),
            "coverage": len(paired) / len(group),
            "years_paired": ", ".join(map(str, sorted(paired["year"].unique()))),
            "pairs_by_year": "; ".join(f"{year}: {count}" for year, count in paired.groupby("year").size().items()),
            "centered_rmse": centered, "normalization_denominator": denominator,
            "normalized_rmse": result["rmse"] / scale,
            "normalized_bias": result["bias"] / scale, "target_x": sign * centered / scale,
        }
        for tracer in CLASSES:
            if target == "Chlorophyll-a" and tracer in paired:
                row[f"mean_{tracer}"] = paired[tracer].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def period_results(runs, pairs, specs):
    """Build exact 2005-start windows, taking one preferred run per family-year."""
    if pairs.empty:
        return {}, pd.DataFrame()
    canonical = [spec.component for spec in specs if spec.include_in_total]
    by_run = dict(tuple(pairs.groupby("Run Name", sort=False)))
    annual, pooled = [], []

    def summarize(data, family, name, period, years, preferred):
        scores = summarize_pairs(data, specs)
        scores = scores.assign(Family=family, **{"Run Name": name, "Period": period, "Preferred": preferred})
        required = scores.loc[scores["component"].isin(canonical)].set_index("component")
        expected = ", ".join(map(str, years))
        complete = (
            set(required.index) == set(canonical)
            and required.index.is_unique
            and required["coverage"].eq(1).all()
            and required["years_paired"].eq(expected).all()
        )
        cost = required["normalized_rmse"].pow(2).mean(skipna=False) if complete else np.nan
        bottom = required.loc[required.index == "bottom_ph", "normalized_rmse"]
        bottom = bottom.item() if len(bottom) == 1 else np.nan
        return scores, {"Family": family, "Run Name": name, "Period": period, "Preferred": preferred,
                        "Unweighted cost": cost, "Bottom pH nRMSE": bottom}

    for family, members in runs.groupby("Family"):
        years = {
            int(row["Year"]): by_run.get(row["Run Name"])
            for row in members.loc[members["Preferred"]].to_dict("records")
        }
        for row in members.to_dict("records"):
            name, year = row["Run Name"], int(row["Year"])
            if name in by_run:
                annual.append(summarize(by_run[name], family, name, str(year), [year], row["Preferred"]))
        for end in range(2006, max(years) + 1):
            window = list(range(2005, end + 1))
            if all(years.get(year) is not None for year in window):
                pooled.append(summarize(pd.concat([years[year] for year in window], ignore_index=True),
                                        family, family, f"2005-{end}", window, True))

    results = {}
    costs = []
    for scores, cost in annual + pooled:
        results.setdefault(cost["Period"], []).append(scores)
        costs.append(cost)
    return {period: pd.concat(results[period], ignore_index=True) for period in sorted(results, key=lambda label: ("-" in label, label))}, pd.DataFrame(costs)
