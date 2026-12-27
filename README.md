# ROMS–COSiNE Narragansett Bay tuning

Notebook-based workflows for evaluating and tuning physical and biological
parameters in the ROMS–COSiNE Narragansett Bay model. The repository includes
cost analysis, candidate generation, constrained physical tuning, and
multi-objective biological tuning against total model cost and bottom-pH
performance.

The model archives and generated tuning outputs are intentionally kept outside
Git. This repository contains the analysis code, scientific configuration,
small provenance tables, and documentation needed to reproduce the workflows
against those local archives.

## Main workflows

| Workflow | Entry point | Supporting files |
|---|---|---|
| Multi-objective biological tuning | `notebooks/tuning/CandidateParameterSetsBio_MultiObjectiveTPE.ipynb` | `roms_tuning/candidate_parameter_utils.py`, `config/parameter_priors.csv`, `docs/MULTIOBJECTIVE_TPE_GUIDE.md` |
| Canonical biological objective audit | `scripts/canonical_mo_bio.py` | `config/canonical_mo_bio_components_no3.csv`, `config/canonical_no3_guardrails.toml`, `docs/CANONICAL_MO_BIO_GUIDE.md` |
| Canonical multi-objective biological tuning | `notebooks/tuning/CandidateParameterSetsBio_Canonical.ipynb` | `roms_tuning/canonical_mo_bio.py`, `config/canonical_parameter_priors_cbn.csv` |
| Canonical nitrogen GP tuning | `notebooks/tuning/CandidateParameterSetsBio_Canonical_GP.ipynb` | `roms_tuning/canonical_gp_rescue.py`, `docs/GP_CANONICAL_RESCUE_GUIDE.md` |
| Continuation review and ranking of what to run next | `notebooks/tuning/MOBIOContinuations.ipynb` | `roms_tuning/continuation_candidates.py`, `roms_tuning/parameter_groups.py`, `records/restart_files_on_drive.csv` |
| Trials combining D13 and C6CHL_0607 | `notebooks/tuning/D13xC6CHLTrials.ipynb` | `roms_tuning/parameter_swap.py`, `roms_tuning/parameter_groups.py` |
| Constrained physical tuning | `notebooks/tuning/CandidateParameterSetsPhysical.ipynb` | `roms_tuning/physical_candidate_utils.py`, `config/physical_tuning_spec.toml` |
| Cost calculation | `notebooks/evaluation/cost_function_v2.ipynb` | `scripts/run_cost_batch.sh`, `config/cost_runs.csv`, `records/cost_analysis_history.csv` |
| Multi-year model skill | `notebooks/evaluation/OPTUNA_66_skill_analysis.ipynb` | `roms_tuning/model_skill_metrics.py`, `config/skill_priority_weights.csv` |
| Parameter analysis | `notebooks/evaluation/ParameterAnalysis.ipynb` | Historical run and cost inputs |
| Recurring canonical biological tuning update | `notebooks/evaluation/CanonicalBioTuningUpdate.ipynb` | `roms_tuning/tuning_update.py`, canonical audit artifacts |
| Marine boundary NO3 exploration | `notebooks/boundary/marine/MarineBoundaryNO3.ipynb` | Marine boundary NetCDF archive, ROMS grid, `local_paths.toml` |
| Marine nutrient observation preparation and climatology | `notebooks/boundary/marine/NO3MarineBoundary_Data.ipynb` | `roms_tuning/marine_boundary_observations.py`, `roms_tuning/marine_boundary_analysis.py`, cruise nutrient archives |
| Marine PON/POC boundary comparison | `notebooks/boundary/marine/PONMarineBoundary_Data.ipynb` | `roms_tuning/marine_boundary_particulates.py`, `roms_tuning/marine_boundary_analysis.py`, particulate archives |
| Marine boundary sensitivity at bay stations | `notebooks/boundary/marine/PONBoundarySensitivity.ipynb` | Cost summaries and station files for control and boundary tests |

`notebooks/legacy/CandidateParameterSets.ipynb` and
`notebooks/legacy/CandidateParameterSetsBio.ipynb` are the
earlier candidate-generation workflows retained for continuity with existing
studies.

The PHYS workflow also audits paired surface-bottom temperature, salinity, and
potential-density stratification by station. PD, BR, and CP are configured as
the Upper Bay group; these diagnostics remain separate from the established
four-component physical objective.

## Requirements

- Python 3.11 or newer
- JupyterLab or Jupyter Notebook
- Access to the local ROMS optimization, cost, and station-file archives

Install the Python dependencies into an isolated environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Copy `local_paths.example.toml` to the Git-ignored `local_paths.toml`, then edit
that one private file for this computer. All active workflows use it. The
environment variables documented in `docs/LOCAL_PATHS_GUIDE.md` remain useful
for temporary overrides.

## Multi-year model skill

`roms_tuning/model_skill_metrics.py` calculates annual and observation-weighted pooled
Jolliff target statistics, normalized Taylor statistics, dimensional RMSE, and
dimensional and observation-SD-normalized MAE, and Ward normalized-MSE cost
from the collocated pairs in cost-summary NetCDF
files. It also creates target and Taylor diagrams plus collocated time-series
and residual diagnostics. Primary production and benthic variables are
excluded by default; CHRP nutrients are included whenever observations exist.

Run the current Optuna 66 analysis with:

```bash
python scripts/model_skill_metrics.py --run OPTUNA_66 --years 2005 2006
```

The default outputs are written below
the configured `skill_root/<run>/<year-range>/`. Existing outputs require
the explicit `--overwrite` option. Component priorities default to one and can
be changed in `config/skill_priority_weights.csv`; each output directory retains a
copy of the weights actually applied. The companion notebook provides an
interactive view without duplicating the calculation logic.

## Getting started

1. Clone the repository and create the environment above.
2. Run the fast regression tests:

   ```bash
   python -m unittest discover -s tests -v
   ```

3. Choose the biological or physical workflow from the table above.
4. Read its guide and review every user-input or action-mode control before
   executing the notebook.
5. Begin in the workflow's non-mutating review or audit mode.

The tuning notebooks can create Optuna studies, candidate files, caches, audit
tables, and quality-control ledgers. Their guides distinguish regenerable files
from user-maintained scientific decisions and provenance.

## Repository conventions

- Scientific choices belong in `config/` or clearly marked notebook controls.
- Reusable parsing, validation, provenance, and candidate mechanics belong in
  `roms_tuning/`.
- Machine-specific paths belong only in the private `local_paths.toml`.
- Command-line entry points belong in `scripts/`; detailed usage belongs in
  `docs/`.
- Generated notebooks, batch logs, caches, databases, and large model outputs
  do not belong in Git.
- Changes to a helper module should include or update its corresponding
  `test_*.py` regression tests.

## Documentation

- [Local paths and SSD migration](docs/LOCAL_PATHS_GUIDE.md)
- [Repository layout](docs/REPOSITORY_LAYOUT.md)
- [Multi-objective biological tuning guide](docs/MULTIOBJECTIVE_TPE_GUIDE.md)
- [Canonical MO-BIO audit and study guide](docs/CANONICAL_MO_BIO_GUIDE.md)
- [Canonical GP guide](docs/GP_CANONICAL_RESCUE_GUIDE.md)
- [Physical tuning guide](docs/PHYSICAL_TUNING_GUIDE.md)
- [Independent-validation guide](docs/INDEPENDENT_VALIDATION_GUIDE.md)
- [First nitrogen-batch recovery checkpoint](docs/FIRST_NIT_BATCH_RECOVERY.md)

## Status

This is an active research repository. Paths, archive schemas, and scientific
decisions are tailored to the Narragansett Bay ROMS–COSiNE tuning workflow and
should be reviewed before reuse in another model configuration.
