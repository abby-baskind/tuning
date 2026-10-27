# Canonical GP rescue study

`CandidateParameterSetsBio_Canonical_GP.ipynb` is an isolated GPSampler branch
for the annual canonical MO-BIO objective. Its purpose is to test whether a
Gaussian-process proposal can improve the accumulated Pareto front when the
user chooses to pause TPE. Sampler switching is always manual.

## Scientific definition

The study uses the same objective version and annual observations as the
canonical TPE v2 study:

1. `Canonical Cost`, including the published outer `1/M` average and CHRP
   nutrient pairs when they are available.
2. `Canonical Bottom pH Objective`.

`PLT-Comparable Cost` excludes CHRP and is retained as diagnostic metadata for
cross-year interpretation. It is not a third Optuna objective. Each model year
remains a separate noisy observation; this is not the pooled multiyear study.

## Isolation

The production root is `~/Desktop/Optimization/GP-CANONICAL` and the study is
`gp_canonical_rescue_v1` in `optuna/gp_canonical_rescue_v1.db`. Generated runs
use the actual GP Optuna trial number, for example `GPR_84`.

The workflow reads the canonical v2 cache under `MO-BIO-CANONICAL` but does not
replace it. It has no continuation planning or writing modes. Completed GP runs
are refreshed into the shared canonical archive and then imported into the TPE
study there, where they may be considered for continuation.

## Environment and sampler

Run the notebook in the Conda environment `my_env`. The validated environment
uses Python 3.12.8 and Optuna 4.9.0. The sampler is configured with seed 42, 10
startup trials, and `deterministic_objective=False`. Imported completed trials
normally exceed the startup count, so the first production proposal is
GP-guided. Only one rescue trial may be `RUNNING`.

## Historical-union bounds

For each active numeric parameter, the effective GP interval is

```text
min(proposed low, eligible historical minimum)
to
max(proposed high, eligible historical maximum).
```

All imported and future GP trials use that one distribution. Review mode shows
the expansion before a study exists. `prepare_study` freezes the intervals;
later observations inside them may be imported idempotently. A newly eligible
value outside them requires a new study version. Values are never clipped.

## Shared hypervolume reference

At first production preparation, the workflow reads the completed canonical
TPE trials and applies the existing reporting convention: 1.05 times each
objective's current maximum, with a `maximum + 1` fallback when required. The
two values are saved in both studies and used for later reporting. This does
not alter either sampler's internal acquisition calculations.

## Safe first use

1. In the canonical TPE notebook, refresh and inspect the canonical v2 cache.
2. Import all currently finished continuation and optimizer runs into TPE.
3. Open the GP notebook with `RUN_MODE = "review"` and inspect eligible runs,
   exclusions, and effective-bound expansion.
4. Select `prepare_study`. This creates the production database, freezes the
   domain and reporting reference, and imports completed annual evidence. It
   does not generate a candidate.
5. Return to `review` and inspect the initialized study.
6. Select `generate_candidates` to create exactly one `GPR_` trial.
7. Inspect the complete candidate summary and nearest-configuration report.
8. Select `write_inputs` only after approving the candidate.
9. Return to `review` and submit the ROMS run.

Candidate input construction matches canonical TPE: all 15 biological tracers
are forced and validated as U3/C4, temperature and salinity require a separate
U3/C4 configuration, and `BSEDPARNAM` points below the remote `OPTUNA`
directory. Existing files are protected unless overwrite is explicitly enabled.

## Result registration

After the run and canonical cost files are available:

1. Refresh the canonical v2 cache in the TPE notebook.
2. In the GP notebook, inspect the matching archive row in `review`.
3. Select `register_results`.

Registration verifies the complete active parameter vector against the frozen
GP trial, passes only the two optimized objectives to Optuna, and stores the
PLT-comparable diagnostic and file/year provenance. Missing or invalid results
leave the trial running.

Then rerun canonical TPE study preparation to import the completed `GPR_` run.
It contributes normally to combined Pareto, hypervolume, future TPE learning,
and continuation analysis while retaining `GP Rescue` provenance.

## Modes and recovery

- `review`: no trial creation or completion.
- `prepare_study`: create/load, validate, and import completed evidence.
- `generate_candidates`: create one running GP trial.
- `register_results`: validate and complete the running trial.
- `write_inputs`: reconstruct and write inputs for exactly one running trial.

Re-running preparation is idempotent. A generated candidate is reconstructed
from SQLite after a restart. Failed simulations are not silently deleted or
replaced; use the explicit `fail_running_trial` helper with a reason if a trial
must be abandoned. Never edit the SQLite database manually. Definition or
compatibility mismatches require a new version rather than bypassing checks.

## Durable outputs

```text
GP-CANONICAL/
├── audit/
├── candidates/
│   ├── gp_candidate_summary.csv
│   └── input_files/
├── figures/
├── optuna/gp_canonical_rescue_v1.db
├── provenance/
│   ├── gp_effective_bounds.csv
│   ├── gp_historical_import.csv
│   ├── gp_study_manifest.json
│   └── gp_trial_provenance.csv
└── quality_control/
```

The production database is intentionally not created during code tests. Create
it only after the desired continuation results have entered the canonical
archive and TPE study.
