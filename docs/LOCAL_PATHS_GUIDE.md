# Local paths and external-storage migration

All active workflows resolve machine-specific locations through the private
`local_paths.toml` in the repository root. It is intentionally ignored by Git.
The tracked `local_paths.example.toml` documents every supported field.

## Normal setup

Copy the example once, then edit the private copy:

```bash
cp local_paths.example.toml local_paths.toml
```

The most important entries are:

```toml
[paths]
optimization_root = "/Users/your-name/Desktop/Optimization"
cost_root = "/Users/your-name/Desktop/COST_FILES"
skill_root = "/Users/your-name/Desktop/SKILL"
marine_boundary_root = "/Users/your-name/Desktop/BaskindTS"
```

Every active notebook displays the resolved paths or uses the same resolver
behind the scenes. Scientific configuration remains in `config/`; changing a
local filesystem path does not change a study fingerprint or scientific rule.

Resolution precedence is:

1. An explicit Python override
2. Environment variable
3. `local_paths.toml`
4. Documented Desktop default

Supported environment variables are `ROMS_OPT_DIR`, `ROMS_COST_DIR`,
`ROMS_SKILL_DIR`, `ROMS_DATA_DIR`, `ROMS_MARINE_BOUNDARY_DIR`,
`ROMS_DOCS_DIR`, `ROMS_LHS_DIR`, and `ROMS_PYTHON_ENV`.

## Moving COST_FILES to an external SSD

Do not edit notebooks when the storage location changes. After the SSD is
mounted and the copied files are verified, change only this line:

```toml
cost_root = "/Volumes/ROMS_DATA/COST_FILES"
```

Use a stable volume name. If the drive is disconnected, source-refresh and
cost-calculation modes will fail with missing-file messages; cached tuning
review can still work when its cache and Optuna database remain under the
configured optimization root.

The safe migration procedure is:

1. Copy rather than move the Desktop folder.
2. Compare file count and total byte count.
3. Verify checksums or run a checksum-based dry synchronization.
4. Update `local_paths.toml`.
5. Run a read-only cache/source audit and one cost-file validation.
6. Keep the Desktop copy until routine use succeeds and another backup exists.

An external SSD should not be the only copy of irreplaceable model data.
