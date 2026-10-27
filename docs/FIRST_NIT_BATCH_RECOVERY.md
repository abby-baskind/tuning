# First nitrogen-batch recovery checkpoint

Created 2026-10-27 after the first four `CB2E1_` candidates were generated,
their inputs were written, and their HPC runs were submitted.

The production study contained 139 COMPLETE imported observations and four
RUNNING candidate trials. `PRAGMA integrity_check` returned `ok` for both the
production database and snapshot at creation time.

Database snapshot:

```text
/Users/akbaskind/Desktop/Optimization/MO-BIO-CANONICAL/optuna/snapshots/model_calibration_bio_canonical_v2_nit_first_batch_running_2026-10-27.db
SHA256 ef80f6df8d1cbf24933338cb74c820e1bc282ecb3e8ec10ce269761d9a816d6a
```

Executed-notebook snapshot:

```text
/Users/akbaskind/Desktop/Optimization/MO-BIO-CANONICAL/audit/notebook_snapshots/CandidateParameterSetsBio_Canonical_first_batch_submitted_2026-10-27.ipynb
SHA256 4a97e9de5adb52fc30208013c5dd489f330006594657d942fa37b1242009d39f
```

Do not overwrite the production database with the snapshot while Jupyter or an
Optuna process is using it. Recover to a new filename first and inspect the
study before any deliberate replacement.
