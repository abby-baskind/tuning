# OPTUNA_66 controlled bridge and chlorophyll experiment

This experiment is deliberately isolated from the active CB3N Optuna study.
It tests whether the historical OPTUNA_66 configuration remains reproducible
under the current model code and separates the effects of `bdenit`, `wsp`, and
the two maximum chlorophyll-to-carbon ratios.

The checked-in design is `config/optuna66_bridge_chl_batch.csv`. It contains
ten unique 2005 runs:

- a four-corner `bdenit` by `wsp` bridge with the OPTUNA_66 chlorophyll ratios;
- six chlorophyll configurations on the OPTUNA_66 `bdenit`/`wsp` background;
- one exact OPTUNA_66 reproduction shared by both tests; and
- one current-target reference connecting `bdenit=3`, `wsp=0.1`, and the
  symmetric `0.02675/0.02675` chlorophyll ratios.

All other biological and sediment parameters come from the archived
OPTUNA_66 row. The workflow validates the four known anchor values before it
creates any state. The dedicated study is `optuna66_bridge_chl_v1`; it is
stored below:

```text
MO-BIO-CANONICAL/experiments/optuna66_bridge_chl_v1/
```

## Safe sequence

Review the fully resolved plan without writing a database:

```bash
conda run -n my_env python scripts/optuna66_experiment.py plan
```

When ready, create the dedicated database and enqueue all ten trials as
`WAITING`:

```bash
conda run -n my_env python scripts/optuna66_experiment.py prepare-study
```

Check state without changing it:

```bash
conda run -n my_env python scripts/optuna66_experiment.py status
```

Starting the batch is intentionally a separate state-changing command. It
moves all ten trials from `WAITING` to `RUNNING`, materializes their four
experimental parameters, validates U3/C4 biological advection, and writes the
twenty ROMS input files:

```bash
conda run -n my_env python scripts/optuna66_experiment.py start-batch
```

The default structural templates are the archived OPTUNA_66 optics and
sediment files in `Optimization/Candidate_Input_Files`. Every biological and
sediment parameter is still resolved from the audited OPTUNA_66 archive row;
the templates provide the ROMS file structure and non-parameter text.

If input rendering is interrupted after activation, the same command can be
run again while all ten trials remain `RUNNING`; it will resume input writing
without creating or activating additional trials. Existing input files are
never overwritten unless `--overwrite` is supplied explicitly.

Do not run `start-batch` until the design, source-data units for the lower
chlorophyll ratios, templates, executable/model-code commit, forcing,
boundaries, and available simultaneous-run capacity have been reviewed.

The reproduction is a parameter/configuration reproduction under the current
code. Historical objective values are not assumed to reproduce, especially
because historical `bdenit` evidence crosses a structural model-code change.
