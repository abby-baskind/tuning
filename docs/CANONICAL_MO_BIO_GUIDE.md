# Canonical MO-BIO audit and study

This workflow recalculates MO-BIO objectives without changing the running
legacy MO-BIO study, its database, its cache, or PHYS. Its default output root
is `/Users/akbaskind/Desktop/Optimization/MO-BIO-CANONICAL`.

`notebooks/tuning/CandidateParameterSetsBio_Canonical.ipynb` is the interactive operational
entry point. It follows the legacy MO-BIO sequence with separate canonical run
modes for review, study preparation, candidate generation, result
registration, and ROMS input writing. The command-line audit remains useful
for quick recalculation and automation.

The active nitrogen-expanded search-space decisions are maintained in
`config/canonical_parameter_priors_nit.csv`. This is the one file to edit when a
scientific parameter decision changes. The completed pre-expansion definition
remains in `config/canonical_parameter_priors.csv` for recovery and interpretation;
do not edit it to change the active study. The full legacy prior inventory
remains a read-only input when constructing exact cross-year configuration
signatures.

## Scientific definition

Each model run remains one annual observation. For component `m`, the standard
year-specific observation population and its collocated model values are used
to calculate

`J_m = mean((model - observation)^2) / (std(observation, ddof=0)^2 + error_m^2)`.

The first Optuna objective is the Ward-style component average

`J = (1 / 12) * sum(J_m * weight_m^2)`.

The rules are:

- Every run in a model year is expected to use the same observation values and
  finite-data mask. The audit selects the modal annual fingerprint as the
  initial standard, preferring the larger population if fingerprints tie in
  support. Once accepted, that year/component fingerprint is locked in
  `canonical_standard_observation_populations.csv`; later refreshes cannot
  silently redefine it. A new model year may add its own standard.
- Every observation in that standard population must have a finite collocated
  model value. A nonstandard population or incomplete model coverage excludes
  the run from Optuna, but never removes it from the archive.
- Surface and bottom components are normalized independently.
- There are always 12 canonical components, so the outer divisor is always 12.
- pH and oxygen use `weight=2`; because the published form squares the weight,
  each receives four times the influence of an unweighted component.
- The weighted-mean value is saved as a diagnostic; it is not optimized.
- Objective two is the bottom-pH normalized RMSE, `sqrt(J_bottom_pH)`, including
  bias.
- The existing observational-error values are explicit in
  `config/canonical_mo_bio_components.csv`.
- In years with CHRP observations, CHRP surface NO3, NH4, and Si pairs are
  pooled with the matching PLT pairs before each canonical component is
  calculated. Every collocated PLT and CHRP pair has equal weight. CHRP does
  not create additional components and therefore does not change `M=12`.
- `PLT-Comparable Cost` recalculates the same 12-component cost without CHRP.
  It is a continuation and year-comparison diagnostic only; Optuna always
  receives the full canonical cost with CHRP where available.
- A CHRP-only surface-nutrient diagnostic is also retained so the added
  observational evidence can be inspected directly.
- Different model years remain separate annual trials. Cross-year pooling is
  diagnostic only and is not part of either objective.

The component CSV is the editable scientific profile. Changing it requires a
new objective version, study name, and database; its SHA-256 digest is included
in study compatibility checks.

The objective remains
`canonical_mo_bio_ward_obs_error_chrp_pooled_v2`. The active study is
`model_calibration_bio_canonical_v2_nit`; its candidates use the short
`CB2E1_<trial>` names. The unchanged objective makes the accumulated annual
evidence comparable, while the new study identity is required because the
search space changed.

The active study has 16 numeric parameters. It retains the preceding 13,
including `reg2` and `bgamma4`, and adds `bgamma7` (0.10–0.30), `bnit`
(0.05–0.20), and `bdenit` (1–3). Historical observations outside these
candidate bounds remain usable evidence through the `observed_support` import
policy. TPE proposals are still restricted to the literature-supported bounds
in the nitrogen prior file. Historical `bdenit` evidence crosses a structural
model-code change and therefore warrants extra scientific caution.

The completed `model_calibration_bio_canonical_v2` database and its original
prior file are an explicit read-only `v2_archive` profile. The active notebook
defaults to the writable `nit` profile and rejects write modes if changed to
the archive profile. The older databases remain untouched.

## Interpretation workflow

Review mode retains every run with complete canonical objectives; there is no
legacy-style arbitrary total-cost threshold. Robust plot scaling is display
only. The notebook writes reusable tables and figures for:

- Exact and near-Pareto fronts and representative endpoint/compromise runs.
- Weighted component attribution for representative runs.
- Annual model-year coverage and exact cross-year parameter matches.
- Future U3/C4 policy context without excluding older configurations.
- Numeric associations, promising intervals, and historical distributions.
- Disjoint promising-versus-other distributions, parallel coordinates,
  pairwise parameter regions, and a user-selected focused parameter.
- Categorical and CPP-option success-rate intervals.
- Strong parameter confounding.
- Cross-validated mixed-type nonlinear importance, always accompanied by
  held-out model-versus-baseline performance.
- Canonical prior readiness and search-budget assessment.
- Ranked and all-run component-contribution heatmaps.
- Observation count, observed variability, and normalization context by year.
- Standard annual observation populations and exact objective-exclusion
  reasons for runs that need repaired cost files.
- Full canonical, PLT-comparable, and CHRP-only diagnostics for interpreting
  matched runs across years.
- Station/depth pH and oxygen RMSE and bias for selected runs; PD, BR, and CP
  are highlighted as Upper Bay stations.
- Multi-year objective and component trajectories for exact parameter matches.
- Trial states, cumulative objective progress, Pareto hypervolume, and TPE
  preference diagnostics when a canonical study is available.
- Objective-space provenance: optimizer family is color, model year is marker
  shape, and Pareto/near-Pareto membership is an outline. Colors are stable for
  CB2E1, prior canonical TPE, MO-BIO TPE, GP, legacy Optuna, and LHS evidence.

The operating cell controls the potentially large diagnostic sets through
`COMPONENT_HEATMAP_MAX_RUNS`, `STATION_DIAGNOSTIC_RUNS`,
`MAX_LINKED_TRAJECTORY_GROUPS`, `FOCUSED_PARAMETER_TO_INSPECT`, and
`INACTIVE_PARAMETERS_TO_DIAGNOSE`. An empty `STATION_DIAGNOSTIC_RUNS` list uses
the representative runs selected by the notebook.

All durable diagnostic tables are under `audit/`; all displayed diagnostic
figures are under `figures/`.

## Continuations

The canonical notebook ranks source-year runs by canonical Pareto rank,
balanced objective performance, and parameter-space diversity while avoiding
configurations already represented in the target year. Selected rows are added
manually to the existing `MO-BIO Year Transitions` worksheet and tagged
`MO-BIO-CANONICAL` in `Notes`; the canonical writer ignores untagged legacy
rows. It writes only rows with `Status=planned`.

Continuation inputs preserve source biological parameters except that they
override all biological tracer advection to U3/C4 and enforce
`AKT_BAK == 15*5.0d-7 m2/s` for consistency with the physical temperature and
salinity background vertical diffusivity. The manifest explicitly records that
the separate physical ROMS configuration must enforce U3/C4 for temperature
and salinity. Backcast writing is intentionally not included yet.

Ordinary canonical candidates follow the same policy: candidate summaries and
trial metadata record U3/C4, the biological writer overrides the A4/A4 baseline,
the biological writer enforces `AKT_BAK == 15*5.0d-7 m2/s`, and every generated
optics input must pass a 15-horizontal-U3 and 15-vertical-C4 validation before
any file is written. Temperature and salinity remain a separate physical ROMS
configuration check.

## Safe sequence

Run an audit first:

```bash
python scripts/canonical_mo_bio.py audit
```

This performs `refresh_and_save`: it creates the separate folder and builds an
independent canonical cache directly from the cost and station NetCDF files.
It writes component metrics, annual objectives, failures, parameters, CPP
states, every tracer's advection scheme, policy-compliance flags, and an
objective manifest. It does not read the legacy MO-BIO cache or create an
Optuna study.

The notebook exposes three data modes:

- `cache`: read `cache/Model_Run_Summary_Bio_Canonical.csv` without opening
  source NetCDF files.
- `refresh`: rebuild in memory without replacing the cache.
- `refresh_and_save`: rebuild and atomically replace the canonical cache and
  refresh diagnostics.

After reviewing those files, initialize the active nitrogen study from the
notebook with `RUN_MODE = "prepare_study"`. The command-line equivalent is:

```bash
python scripts/canonical_mo_bio.py prepare-study
```

Run study preparation in the project's Python 3.11+ environment from
`requirements.txt`; unlike the audit command, it requires Optuna.

This creates `model_calibration_bio_canonical_v2_nit.db`; it does not create
candidates. It imports eligible observations from all optimizer families,
including the archived canonical-v2 and GP studies. The notebook preparation
cell also copies the frozen canonical-v2 hypervolume reference for comparable
reporting. Hypervolume is a diagnostic only and never changes TPE's objective
values.

Only completed runs with valid canonical objectives and complete active
parameters are imported. No placeholder is created for a RUNNING trial.
When those trials finish, rerun `prepare-study`; import is idempotent by run
name, so existing canonical trials remain unchanged and newly completed runs
are added. The existing user-reviewed correction ledger is read and applied to
the import table, while its canonical issue and application audits are written
under the new output root.

Before preparing the study, inspect
`quality_control/canonical_objective_exclusions.csv`. It lists every excluded
run and affected source component, expected and actual observation counts,
paired count, coverage, and a recommended repair action. Corrected cost files
are automatically reconsidered the next time `refresh_and_save` is run; there
is no permanent exclusion list to maintain.

Also inspect `Standard Matches Current Modal` in
`audit/canonical_standard_observation_populations.csv`. A `False` value means
the archive's currently dominant population differs from the locked v2
standard. Do not delete or replace the locked standard merely to make that
warning disappear: intentionally changing an established year's population
requires a new objective version and study.

Both commands accept `--output-root`, `--inventory-file`, `--cost-root`,
`--legacy-cache`, and `--components-file`. The CLI defaults to the nitrogen
prior file. In the notebook, the clearly marked `STUDY_PROFILE_KEY` controls
the profile; keep it set to `"nit"` for actions.

For the first nitrogen batch, use four 2005 candidates, common initial
conditions, no anchor run, and the `CB2E1_` prefix. Candidate generation is a
separate deliberate action after study preparation. It does not happen during
an audit or preparation run.

## Output layout

```text
MO-BIO-CANONICAL/
├── audit/
│   └── canonical_standard_observation_populations.csv
├── cache/Model_Run_Summary_Bio_Canonical.csv
├── candidates/v2_nit/
├── figures/v2_nit/
├── optuna/
│   ├── model_calibration_bio_canonical_v2.db          # archived
│   └── model_calibration_bio_canonical_v2_nit.db      # active
├── provenance/v2_nit/
├── quality_control/
│   └── canonical_objective_exclusions.csv
└── run_maps/
```

Audit, cache, and objective-quality files are shared because the scientific
objective did not change. Candidate, figure, and study-provenance outputs are
namespaced under `v2_nit` so they cannot overwrite archived-v2 artifacts. The
old canonical database, old MO-BIO database, database snapshots, and all legacy
cost files remain recoverable; the NetCDF files are read-only inputs.
