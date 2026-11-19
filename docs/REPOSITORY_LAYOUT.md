# Repository layout

The repository separates scientific configuration, reusable calculations,
interactive notebooks, command-line interfaces, documentation, and tests.

```text
config/       Editable scientific CSV and TOML inputs
docs/         Authoritative workflow and recovery guides
notebooks/    Guided boundary, tuning, evaluation, and legacy notebooks
records/      Small tracked operational ledgers
roms_tuning/  Importable Python implementation
scripts/      Command-line entry points and batch orchestration
tests/        Regression tests
```

Generated databases, candidate files, figures, model output, cost summaries,
and caches remain outside Git under roots configured by `local_paths.toml`.

## Where a change belongs

- A parameter range, allowed option, component definition, or scientific
  weight belongs in `config/`.
- A reusable calculation or validator belongs in `roms_tuning/`.
- A guided sequence and interpretation notes belong in a notebook.
- A noninteractive launcher belongs in `scripts/`.
- Detailed rationale, recovery, and troubleshooting belong in `docs/`.
- A behavioral code change requires a corresponding test in `tests/`.

`notebooks/legacy/` is retained for historical recovery. Those notebooks are
not modernized automatically and should not be used to create new studies.
