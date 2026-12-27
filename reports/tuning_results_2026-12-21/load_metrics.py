"""Compute per-target metrics for the Tuning Results write-up.

Uses the same functions as notebooks/tuning/MOBIOContinuations.ipynb, so the numbers
match that notebook. Only the cost files are read (no station files), which is enough
for the 12 canonical targets and CHRP. Takes a few minutes.

Usage:  python load_metrics.py data
"""
import sys
from pathlib import Path
project = Path("/Users/akbaskind/Documents/Python Scripts/ROMS/ROMS-COSiNE-NB_Tuning")
sys.path.insert(0, str(project))
import numpy as np, pandas as pd
from roms_tuning import candidate_parameter_utils as cpu
from roms_tuning import canonical_mo_bio as cmo
from roms_tuning import continuation_periods as analysis
from roms_tuning import continuation_review as review
from roms_tuning import independent_validation_core as iv
from roms_tuning.paths import load_project_paths

out = Path(sys.argv[1])
paths = load_project_paths()
profile = cmo.canonical_study_profile("cbn")
workbook = paths.optimization_root / "FileNames.xlsx"
ledger = cpu.load_year_transition_plan(workbook, sheet_name=review.SHEET)
master = cpu.normalize_run_inventory_names(pd.read_excel(workbook, sheet_name="Master"))
specs = cmo.load_component_specs(profile.components_file(project / "config"))
validation = iv.load_config(project / "config" / "independent_validation.toml")

families = ["D13", "D12", "C6CHL_0607", "C6CHL_0207", "OPTUNA_66", "OPTUNA_76",
            "OPTUNA_BIO_CANONICAL_V2_135", "D13C6_CHL", "D13C6_NIT", "D13C6_PLANK", "D13C6_RECYC"]
runs = review.inventory(master, paths.cost_root, ledger)
runs = runs.loc[runs["Family"].isin(families) & runs["Cost File"].notna()].copy()
runs["Station File"] = np.nan  # cost-file targets only; skips the slow chlorophyll read
runs["Preferred"] = True
print(runs[["Family", "Year", "Run Name"]].to_string())
pairs, status = analysis.load_pairs(runs, paths, specs, validation)
metrics, costs = analysis.period_results(runs, pairs, specs)
canonical = [s.component for s in specs if s.include_in_total]
pd.Series(canonical).to_csv(out / "canonical_components.csv", index=False)
pd.concat([m.assign(Period=p) for p, m in metrics.items()]).to_csv(out / "metrics.csv", index=False)
costs.to_csv(out / "costs.csv", index=False)
# Keep only the nitrate pairs; the full table is ~34 MB and the figures need only these.
nitrate = pairs.loc[pairs["component"].isin(["surface_no3", "bottom_no3", "chrp_surface_no3"])]
nitrate.to_csv(out / "nitrate_pairs.csv", index=False)
print(costs.to_string())
