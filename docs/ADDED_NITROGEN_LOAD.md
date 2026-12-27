# The added nitrogen load: deposition and urban runoff

Checked 2026-12-22. No run uses the suggested load yet; test river files for 2006 and 2008 were made on 2026-12-23. The full version, with every year 2005-2022, timing,
references and a function to make new river files, is `notebooks/evaluation/RiverNitrogenForcing.ipynb`. The detailed checks are in `RiverNitrogenChecks.ipynb`.

## What is applied now (million mol N per year)

| | NO3 | NH4 | Total | Source |
|---|---|---|---|---|
| Deposition | 7.5 | 87.5 | 95.0 | Rain from Joyce et al. (2020): 3 NO3, 35 NH4. Divided by 0.4, assuming 60% of deposition is dry (Zhang et al. 2018) |
| Urban runoff | 7.06 | 54.9 | 61.9 | NBEP (2017) total nitrogen, split 11.4% NO3 / 88.6% NH4 (Nixon et al. 1995) |
| **Total** | **14.6** | **142.4** | **157.0** | 2,198 tonnes N per year |

It is the same every year and is split equally over 19 river and treatment plant inflows (105 t NH4-N per year each).

## What it should be

| Option | NO3 | NH4 | Total | Tonnes N | Change |
|---|---|---|---|---|---|
| Applied now | 14.6 | 142.4 | 157.0 | 2,198 | |
| Deposition corrected only | 19.4 | 96.0 | 115.4 | 1,616 | -26% |
| Deposition and runoff corrected, organic nitrogen left out | 33.6 | 48.2 | 81.8 | 1,146 | -48% |
| **Same, plus 33.5 of organic nitrogen as detritus (suggested)** | **33.6** | **48.2** | **115.3** | **1,615** | **-27%** |
| Organic left out, if runoff were 75% NH4 (Nixon Table 16 as printed) | 19.4 | 62.5 | 81.9 | 1,147 | -48% |
| Organic left out, with Nixon's smaller runoff total | 25.1 | 45.3 | 70.4 | 986 | -55% |

**Deposition**, from Joyce et al. (2023), Table 2: NO3 12.3 (rain 3.1, dry 9.2), NH4 41.1 (rain 34.9, dry 6.2).
Their full total is 64.8, including 11.4 of organic nitrogen, which they estimated.

**Runoff**, from Nixon et al. (1995), Table 16: about 4 NO3, 13 NH4 and 20 organic, 37 in total. So 46% is inorganic. The forcing's
11.4% / 88.6% split matches 4.2 / 37 for NO3 with everything else, including the organic nitrogen, counted as NH4. This is
inferred from the numbers; D. Ullman can confirm it. The suggested value keeps the 61.9 total
and adds the organic part (33.5) as detritus. The river files already treat organic nitrogen from rivers this way (total nitrogen minus NO3 and NH4,
dissolved and particulate together). The model works out the carbon and phosphorus in detritus itself, so river TIC, alkalinity and PO4 do not change.

**NO3 or NH4 in runoff.** Table 16 implies 75% NH4, but its footnote says 25%, citing Hanson (1982). Hanson's storm plots support the
footnote: values read by eye from nine storms, weighted by land use, give about 27% NH4 (residential 11%, highway 36%, commercial 36%,
industrial 55%). The two Table 16 values look swapped. The suggested runoff is therefore 21.3 NO3 and 7.1 NH4.

## Write-up text

One paragraph for each method, and one for the river and plant load, are in Section 8 of `RiverNitrogenForcing.ipynb`. Matching figures are in
`Desktop/RIVER_NITROGEN/figures` (`current`, `suggested`, `both`, `evidence`).

## What is still uncertain

- **NO3 or NH4 in runoff.** The 25% NH4 rests on a few storms in 1979-1980, read by eye from plots, with only two residential storms.
- **Overlap with runoff from ungauged riparian areas.** Codiga (2020) estimates 22 for all land that drains straight to the bay, using the concentration of a suburban river. The river
  files already hold about 10 of that in four small streams. The added runoff (61.9) covers much of the same land, about 70% of which is built up (Nixon et al. 1995).
  If Codiga is right, only about 12 is missing and the added load would be about 65 instead of 115.
- **Runoff size.** 37 (Nixon et al. 1995 and 2008) or 61.9 (Krumholz 2012). The runoff samples are from 12 storms in 1979-1980.
  The organic share comes from national ratios, not from samples of this bay.
- **Organic nitrogen.** Most of it in runoff is probably dissolved (Nixon et al. 1995 assumed the same mix as rivers). As detritus it sinks and can break down fully,
  so 33.5 is an upper limit. The organic nitrogen in deposition (11.4, assumed by Joyce et al. 2023) is left out.
- **Rain.** The Providence values are applied to the whole bay. Joyce et al. (2020) concentrations x rainfall x bay area give 28 million mol,
  not 38, with much more NO3.
- **Dry deposition.** Ammonia was measured only in fall 2019 and 2020. Dry nitrate is from 1990.
- **Change over time.** Rain NH4 rose about six-fold between 1990 and 2017, so the 2017 value may be too high for 2005.
- **Location.** Equal shares put as much in tiny plants as in large rivers.

## Sources

- Joyce et al. 2023, https://doi.org/10.1029/2023JG007414
- Joyce et al. 2020, https://doi.org/10.1088/2515-7620/aba637
- Zhang et al. 2018, https://doi.org/10.5194/acp-18-9091-2018
- NBEP 2017, State of Narragansett Bay and Its Watershed, Ch. 8, and errata Table 10
- Nixon et al. 1995, https://doi.org/10.1007/BF00000805, Tables 3, 4, 13 and 16
- Codiga 2020, https://doi.org/10.6084/m9.figshare.12573851. Its runoff from ungauged riparian areas is based on Nixon et al. 2008, https://doi.org/10.1007/978-0-387-35299-2_5,
  and Fulweiler and Nixon 2005, https://doi.org/10.1007/s10533-005-0444-7 (both cited through Codiga, not read)
- Hanson 1982, Figs. 2-4 and 6-11, https://digitalcommons.uri.edu/ma_etds/100
- D. Ullman write-up, "nutrients_atm-dep_urban-runoff"
