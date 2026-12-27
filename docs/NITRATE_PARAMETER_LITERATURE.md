# Literature check: parameters that control nitrate

Checked 2026-12-22. Reference run: D13C6_CHL. Nothing here has been run in the model.

## `bnit` (sediment nitrification, 1/day at 20 C, 10 cm layer)

Published rates cannot be used directly. They apply to the thin layer that contains oxygen (about 1 mm), while `bnit` acts on all
ammonium in a 10 cm layer.

| Source | Rate | Layer |
|---|---|---|
| Laurent et al. 2016, Table 2 | 20 original, 50 optimized; range 0.05-50 1/day | oxygenated part of a resolved sediment |
| Moriarty et al. 2017, Table 3 and sensitivity runs | 100 1/day; tests at 50 and 200 | same |
| Testa et al. 2013, Table 2 | 0.131 m/day reaction velocity, theta 1.123 | about 1 mm aerobic layer over 10 cm |

Rough conversion: 20-50 1/day x 1 mm / 100 mm = 0.2-0.5 1/day. This is an upper estimate, because ammonium is lower near the surface.

**Narragansett Bay test.** Seitzinger et al. 1984 found about 35% of the nitrogen mineralized in the sediment is denitrified.
Offline steady-state estimate, water held fixed (same method as NitrogenSources.ipynb, Section 4):

| `bnit` | D13C6_CHL 2005 | D13 2006 | C6CHL_0607 2006 |
|---|---|---|---|
| 0.05 | 37% | 30% | 25% |
| 0.15 | 44% | 39% | 33% |
| 0.20 | 47% | 42% | 36% |
| 0.30 | 53% | 48% | 41% |
| 0.50 | 61% | 56% | 50% |

The current 0.15 already matches or exceeds the measured share. 0.5 does not fit it.
Part of the modeled denitrification uses nitrate from the water, so this share is an approximate comparison.

## Other parameters

| Parameter | D13C6_CHL | Published |
|---|---|---|
| `bgamma7`, nitrification in the water (1/day) | 0.25 at 15 C, Q10 = 5 | 0.05 (Fennel et al. 2006, which cites 0.1); 0.07 (CoSiNE, San Francisco Bay, Wang et al. 2021) |
| `rrb1`, `rrb2`, basal respiration (1/day) | 0.4 | 0.0175 for diatoms (MOHID manual); 5-6% of maximum growth in two models. Seen in search summaries only |
| `bgamma5`, detritus decay (1/day) | 0.2 | 0.01-0.25 (Fennel et al. 2006) |
| `wsd`, detritus sinking (m/day) | 5 | 1 for large detritus, range 0.009-25 (Fennel et al. 2006) |
| `reg1`, `reg2`, zooplankton excretion (1/day) | 0.2, 0.1 | 0.2, 0.2 (Wang et al. 2021); 0.1 basal (Fennel et al. 2006) |
| `pis1`, `pis2`, NH4 inhibition | 5.59, 1.59 | 1.5 for both (Wang et al. 2021) |

## What past 2005 runs show

Change in annual mean bias. Several parameters differ in each pair, so these are guides, not single-parameter effects.

| Change | Surface NO3 (uM) | Bottom pH |
|---|---|---|
| A10 to A7: `rrb` 0.3 to 0.4, `rrg` 0.2 to 0.3, `bgamma4` 0.1 to 0.2 | +4.4 | -0.18 |
| A18 to LHS_4: `bgamma7` 0.25 to 0.45, `bgamma5` 0.20 to 0.25, plus `bUmax`, `bdenit` | +0.7 | -0.03 |
| A18 to LHS_7: `bgamma5` 0.20 to 0.35, plus `bUmax`, `bdenit` | +0.8 | -0.04 |

In all three, lower nitrate comes with higher pH: roughly 0.04-0.05 pH units per uM.

## Sources

- Fennel et al. 2006, https://catz.ocean.dal.ca/memg/pubs/Fennel_Wilkin_et_al_GBC_06.pdf
- Laurent et al. 2016, https://bg.copernicus.org/articles/13/77/2016/
- Moriarty et al. 2017, https://bg.copernicus.org/articles/14/1919/2017/
- Testa et al. 2013, https://www.chesapeakebay.net/files/documents/testa_sediment_flux_modeling_simulating_nitrogen_phosphorus_and_silica_cycles.pdf
- Seitzinger et al. 1984 (abstract), https://www.osti.gov/biblio/7056893
- Fulweiler and Heiss 2014, https://tos.org/oceanography/assets/docs/27-1_fulweiler.pdf
- Wang et al. 2021, https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2021.633707/full
- MOHID manual (search summary only), http://www.mohid.com/PublicData/Products/Manuals/WaterQualityModuleManual.pdf
