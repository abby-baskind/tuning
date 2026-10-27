# Pre-nitrogen recovery checkpoint

This checkpoint preserves the repository and completed Optuna studies before
the canonical nitrogen search-space expansion and repository reorganization.

Created: 2026-10-27

## Git checkpoint

- Tag: `pre-nit-reorganization-2026-10-27`
- Commit: `c64e40f15ac9d21d956b32d1d8a15a382794997b`
- Tests at checkpoint: 73 passed

Inspect the checkpoint without changing the current branch:

```bash
git show pre-nit-reorganization-2026-10-27
```

Create a separate recovery branch from it:

```bash
git switch -c recover-pre-nit pre-nit-reorganization-2026-10-27
```

Restore one file into the current branch only when that is the intended action:

```bash
git restore --source pre-nit-reorganization-2026-10-27 -- PATH_TO_FILE
```

## Optuna database snapshots

Canonical v2 contained 139 COMPLETE trials and no RUNNING trials:

```text
/Users/akbaskind/Desktop/Optimization/MO-BIO-CANONICAL/optuna/snapshots/model_calibration_bio_canonical_v2_pre_nit_2026-10-27.db
SHA256 88721ae70734705f39fde2611b1a8786334243f601cffacc3fb5ac6b875390b4
```

The original GP rescue study contained 134 COMPLETE trials and no RUNNING
trials:

```text
/Users/akbaskind/Desktop/Optimization/GP-CANONICAL/optuna/snapshots/gp_canonical_rescue_v1_pre_nit_2026-10-27.db
SHA256 f990c9aa11b2b3284643105be2bd5bb3512f4108c417f3cbc1e2a30b92580224
```

Both snapshots returned `ok` from SQLite `PRAGMA integrity_check` immediately
after creation. Keep the production databases and these snapshots separate.
To recover, first copy a snapshot to a new database filename and inspect it;
do not overwrite a production database while a notebook or Optuna process is
using it.
