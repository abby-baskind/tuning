# Exploratory independent-validation workflow

## Purpose

`scripts/independent_validation.py` evaluates one ROMS-COSiNE run family against data
that were not part of the existing cost summaries. Annual continuation files
are discovered automatically and reported both annually and as a pooled run
family. The workflow is exploratory: it calculates no pass/fail classification
and makes no claim that non-contemporaneous data are paired validation data.

The implementation is split deliberately:

- `config/independent_validation.toml` contains scientific choices and
  observation-file locations;
- `roms_tuning/independent_validation_core.py` loads, checks, and matches data;
- `roms_tuning/independent_validation_plots.py` creates figures;
- `scripts/independent_validation.py` is the command-line orchestrator; and
- `tests/test_independent_validation.py` contains regression tests.

The model/cost root, output root, and station-definition root come from the
private `local_paths.toml`; see `docs/LOCAL_PATHS_GUIDE.md`.

Use the Conda environment `my_env`.

## Running a validation

Review `config/independent_validation.toml`, then run:

```bash
conda run -n my_env python scripts/independent_validation.py --run OPTUNA_66
```

The default output is:

```text
<configured skill_root>/<run>/independent_validation/<year-range>/
```

An existing nonempty output directory requires `--overwrite`. When requested,
the old generated directory is replaced completely so obsolete figures cannot
be confused with the current report. A subset can be run with, for example,
`--components chlorophyll nbc`.

## Run-family and time requirements

The workflow discovers files named
`ocean_sta_<run>_<year>.nc`. Every annual file must contain a complete,
uninterrupted 30-minute UTC time axis from January 1 through the inclusive
January 1 endpoint of the next year. Missing years, timestamps, duplicate
internal times, or irregular intervals stop the analysis.

Adjacent annual files share one endpoint; only one copy contributes to local
daily aggregation. Model timestamps are converted from UTC to DST-aware
`America/New_York` time. A complete Eastern local day has 48 records normally,
46 at the spring transition, and 50 at the fall transition. No partial daily
chlorophyll mean is calculated. A final local day that extends beyond the
outer UTC simulation boundary is recorded as unsupported rather than mistaken
for an internal model gap.

## NBFSMN surface chlorophyll

Observed daily surface chlorophyll is compared with the daily local-time mean
of:

```text
chlorophyll1 + chlorophyll2
```

Model `mg chlorophyll m-3` and observed `µg L-1` are numerically equivalent.
Only raw chlorophyll is analyzed; no log transformation is applied. One
multi-panel time-series PNG contains all stations and years. Annual/pooled
Jolliff target diagrams include a table of sample count, dimensional bias,
RMSE, and correlation for every point. The emphasized unit circle marks
`nRMSE = 1`; points inside it have `nRMSE < 1`, and points outside it have
`nRMSE > 1`.

## NBC discrete samples

Only the six approved bay stations are used. Four are dedicated named station
matches. Bullock Reach Buoy uses `BR (mean)` as a nearby proxy, and Conimicut
Point uses `Oviatt production sta 9` as a nearby proxy. Proxy status and
horizontal distance remain in every matched row and figure.

The original elemental ppb columns are authoritative. Concentrations are
recalculated with the atomic weights in the TOML file; pre-existing converted
columns are not silently trusted. Comparisons are:

| Observation | Model |
|---|---|
| Temperature | `temp` |
| Salinity | `salt` |
| NO3+NO2 as N | `NO3` |
| `(NO3+NO2) - nitrite` as N | `NO3` |
| NH3 as N | `NH4` |
| Orthophosphate as P | `PO4` |
| Silicate as Si | `SiOH4` |
| Chlorophyll-a, when available | `chlorophyll1 + chlorophyll2` |

The NO3+NO2 and derived-nitrate comparisons are separate diagnostics and are
never counted as independent components of a composite score. NBC pH is
excluded.

Naive collection times are interpreted as Eastern local clock times, converted
to UTC, and matched to the nearest 30-minute output. The maximum difference is
15 minutes; an exact tie selects the earlier output.

ROMS sigma-layer depths are calculated at the matched time. A sample shallower
than the top cell center uses the top cell. A sample between centers is linearly
interpolated. A sample below the bottom center uses the bottom cell if it is no
more than 0.5 m below the instantaneous modeled seabed; deeper samples are
excluded. Every method and exclusion is retained.

Nutrient variables share annual and pooled target diagrams. Exact-only (`E`)
and exact-plus-proxy (`E+P`) points are shown separately. Each target diagram
includes sample count, dimensional bias, RMSE, and correlation. Each variable
has one multi-panel time-series PNG containing every station and model year.

## PLT DIC and total alkalinity

The PLT file is a non-contemporaneous seasonal plausibility check. Its recorded
coordinates are known to be wrong; all records are assigned explicitly to the
dedicated PLT model station. Only DIC and TA are used.

- Source depth 0 means model surface (uppermost layer).
- Source depth 7 means model bottom (deepest layer).
- `µmol L-1` observations and `mmol m-3` model concentrations are numerically
  equivalent for this comparison.
- DIC or TA above 2500 µmol L-1 is excluded.
- An analyte whose associated measurement temperature exceeds 45 °C is
  excluded.
- Observational replicates remain separate. Their source names, group IDs,
  ranges, and completeness flags are preserved.
- Replicates receive fractional weights totaling one per sampling event in
  summary medians; the individual values are never averaged or hidden.
- An incomplete record flagged as a possible duplicate remains visible but is
  omitted from primary summary annotations.

Model values are taken at 07:30 local time. Each recent observation is compared
with a separate ±7-calendar-day window in every earlier model year. Figures
show surface and bottom seasonal cycles and cross-era differences. No target
diagram, paired RMSE, or pass/fail threshold is produced for DIC or TA.

## Audit trail

The output contains:

```text
figures/             high-resolution PNG figures
matched_data/        every matched value and model intermediate used
quality_control/     exclusions and strict model-time checks
tables/              compact statistics behind figure annotations
provenance/          applied TOML and explicit station mappings
validation_manifest.json
```

Generated figures are the primary reporting products, but no point is visible
only in a figure: the corresponding matched row and matching metadata are
retained in CSV form.

