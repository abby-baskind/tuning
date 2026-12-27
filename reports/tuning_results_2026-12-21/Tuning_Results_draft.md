# Tuning Results (draft, 21 Dec 2026)

*Interim ranking. More runs are still to come before a final choice.*

Throughout, **cost** means the unweighted cost: the mean of the 12 canonical squared nRMSEs, the same number used in the continuation review. Lower is better. nRMSE divides each RMSE by the spread of the observations, so a value near 1 means the model's error is about as large as the observed variability.

## Summary

- **D13 is the strongest run so far.** It has the lowest cost in 2005 (0.97), the lowest pooled cost over 2005–2007 (1.25), and the lowest cost in 2007 (2.20). D12 is a close second. C6CHL_0607 and C6CHL_0207 follow.
- **No run gets both nitrate and bottom pH right.** The runs with the best bottom pH have the worst nitrate, and the reverse. This holds across every family, including the new D13C6 process-swap runs.
- **2007 is not as bad as its cost suggests.** Most of the jump in cost comes from nitrate. The model's nitrate errors in µM grew only slightly in 2007. The observed nitrate was much lower and less variable that year, so the same size error counts for twice as much.
- **Two of the four D13C6 runs are worth continuing to 2006: D13C6_CHL and D13C6_RECYC.** OPTUNA_76 and V2_135 should not go further.

## Results based on 2005–2006

The leading runs from 2005–2006 are C6CHL_0607, C6CHL_0207, D13 and OPTUNA_66 (D12 is effectively tied with D13). I base this mainly on pH and nitrate at both PLT and CHRP.

**[Figure: CONTINUATIONS/2005-2006/target_diagrams/bottom_ph.png]**

The target diagram of bottom pH shows that our leading runs are not the best for bottom pH, but they are far from the worst. The runs with the best bottom pH are let down by poor nitrate. No run in 2005–2006 is within 1 nRMSE for surface nitrate at PLT, but our leaders are some of the closest.

**[Figure: CONTINUATIONS/2005-2006/target_diagrams/surface_no3.png]**

CHRP surface nitrate tells a similar story, although the best run at CHRP is not the same as the best run at PLT.

**[Figure: CONTINUATIONS/2005-2006/target_diagrams/chrp_surface_no3.png]**

### Newly finished: OPTUNA_76 through 2007 and V2_135 through 2006

**[Figure: figures/cost_by_year.png]**

- **OPTUNA_76** has one of the best bottom pH scores in 2005 (nRMSE 0.65), but its cost is the highest of the continued runs every year: 1.56 in 2005, 1.67 in 2006 and 3.41 in 2007. Its surface nitrate error is among the largest (nRMSE 2.24 in 2005). It is not a candidate for further years.
- **OPTUNA_BIO_CANONICAL_V2_135** is the only run whose cost dropped from 2005 to 2006 (1.93 to 1.51), and its bottom pH stays good in both years (0.68). Its nitrate is the weakest of any run: surface nitrate nRMSE 2.70 in 2005, and the largest CHRP surface nitrate error in 2006 (RMSE 19.5 µM). Like OPTUNA_76, it sits at the good-pH, poor-nitrate end of the trade-off. I would not continue it to 2007.

| Run | 2005 | 2006 | 2007 | Pooled 2005–2006 | Pooled 2005–2007 |
|---|---|---|---|---|---|
| D13 | 0.97 | 1.26 | 2.20 | 1.03 | 1.25 |
| D12 | 0.99 | 1.29 | 2.26 | 1.05 | 1.28 |
| C6CHL_0607 | 1.16 | 1.19 | 2.42 | 1.10 | 1.35 |
| C6CHL_0207 | 1.15 | 1.30 | 2.47 | 1.13 | 1.39 |
| OPTUNA_66 | 1.28 | 1.42 | 2.95 | 1.25 | 1.54 |
| OPTUNA_76 | 1.56 | 1.67 | 3.41 | 1.51 | 1.84 |
| V2_135 | 1.93 | 1.51 | — | 1.63 | — |

## Results from 2005–2007

Fewer runs have been continued through 2007, and the ones that reached it are the leading runs. Every one of them has a much higher cost in 2007 than in 2005 or 2006: the cost roughly doubles. The ranking does not change much, though. D13 and D12 stay best, and OPTUNA_66 and OPTUNA_76 stay worst.

## 2007 on its own

Because 2007 is weaker for every run, it makes sense to look at it separately.

**[Figure: CONTINUATIONS/2007/rmse_heatmap.png]**

D13 is the strongest of the 2007 group, with comparatively low pH and nitrate errors.

### Why 2007 scores worse

**[Figure: figures/cost_change_2007.png]**

Nitrate accounts for most of the increase. For D13, surface and bottom nitrate together add 0.61 of the 0.94 rise in cost (65%). Silicate adds another 0.16 (17%). Bottom pH adds only 0.03.

**[Figure: figures/plt_nitrate_monthly.png]**

The nitrate increase comes mostly from the observations, not from the model getting worse:

- In 2005 and 2006, observed PLT surface nitrate is high in winter (up to about 10–12 µM), drops to near zero from spring through summer, and recovers in October–December.
- In 2007, observed nitrate is high only in January. It stays near zero from February through December, with no fall recovery: November and December average about 1 µM, compared with about 8–11 µM in the other two years.
- The model follows roughly the same seasonal cycle in all three years. Its surface nitrate RMSE grew only from 5.7 to 6.4 µM (13%).
- The observed spread shrank from 4.7 to 2.6 µM. nRMSE divides by that spread, so it doubled (1.21 to 2.45) even though the error in µM barely changed.
- The number of samples is about the same each year (45–49), so this is not a sampling gap.

CHRP shows the same thing. CHRP surface nitrate errors decrease in µM from 2006 to 2007 (RMSE 13.6 to 12.3 µM), but the observed spread also fell (9.0 to 6.8 µM), so the nRMSE rose (1.51 to 1.79). CHRP's December 2007 nitrate is also low (5.8 µM vs 17.4 µM in December 2006). Two independent datasets both show low nitrate in late 2007, which suggests a real feature of that year rather than a problem with one dataset.

Two other points:

- **Silicate is a genuine increase in error.** Observed silicate was higher in 2007 (surface mean 17.2 µM vs 12.2 µM in 2006), and the model did not follow it, so its underestimate grew.
- **The model overestimates summer nitrate in every year.** From July to September, the model has 3–9 µM at PLT where the observations are below 1 µM. This is a persistent bias, separate from the 2007 issue.

Be careful comparing sediment oxygen flux between years. Its observations are the same 17 measurements in every year, so changes in its score reflect only the model, not the conditions in a particular year. For D13 it barely changes (nRMSE 0.53 in 2006, 0.55 in 2007).

**Next step:** check whether the 2007 forcing (river discharge and nitrate load, wind, light) explains the low observed nitrate, for example a dry year or a late-year bloom. If it does, the same drivers can flag other years likely to score poorly.

## D13 × C6CHL_0607 process-swap runs (D13C6)

These four 2005 runs combine our two strongest parents. Each starts from C6CHL_0607 and takes whole groups of biological processes from D13. All four keep C6CHL_0607's chlorophyll-to-carbon ratios and its newer advection and mixing settings.

| Run | Processes taken from D13 |
|---|---|
| D13C6_NIT | nitrogen cycling (nitrification, denitrification) |
| D13C6_RECYC | detritus (sinking, remineralization) + nitrogen cycling |
| D13C6_PLANK | phytoplankton growth + grazing |
| D13C6_CHL | all four: growth, grazing, detritus, nitrogen |

**[Figure: figures/d13c6_heatmap.png]**

What each swap did, compared with C6CHL_0607:

- **NIT changed almost nothing.** Its errors match C6CHL_0607 on every target (cost 1.14 vs 1.16). D13's nitrogen-cycling parameters alone do not explain why D13 does better.
- **RECYC has the lowest 2005 cost of any run so far (0.94), and the best nitrate.** Surface nitrate nRMSE is 0.92, better than both parents (D13 1.17, C6CHL_0607 1.63). But its bottom pH is the worst of the group (1.09). The model's bottom pH is biased high, and bottom oxygen is worse too. D13's detritus parameters are what reduce the nitrate error.
- **PLANK has the best bottom pH (0.64) and the worst nitrate (2.05).** D13's growth and grazing parameters push the model the other way.
- **CHL, with all four groups from D13, is close to D13 itself** (cost 1.00 vs 0.97). It has better bottom pH than D13 (0.80 vs 0.89), but worse nitrate (1.37 vs 1.17). CHL differs from D13 only in the chlorophyll ratios and the physics, so those two changes trade some nitrate for some pH.

The effects on nitrate roughly add up. Starting from C6CHL_0607, adding the RECYC and PLANK changes together predicts a surface nitrate nRMSE of 1.34, and CHL actually has 1.37. Bottom pH does not add up: the prediction is 1.01, but CHL has 0.80. Combining the groups helps pH more than either group alone.

**[Figure: figures/no3_ph_tradeoff.png]**

The trade-off between nitrate and bottom pH shows up again. Every run falls along the same diagonal, and the swaps only move a run along it. The detritus group moves runs toward better nitrate, and the growth and grazing group moves them toward better pH.

### Which D13C6 runs to continue

- **D13C6_CHL: continue.** Its cost is close to D13's, its bottom pH is better, and it uses the newer physics. It is the closest thing we have to "D13 on the current model setup".
- **D13C6_RECYC: continue.** It has the lowest 2005 cost and the best nitrate. Since nitrate is what fails in 2007, it is worth seeing whether its lower nitrate holds up. Its bottom pH is the main risk.
- **D13C6_NIT: skip for now.** The continuation ranking puts it first because its parameters differ from runs already continued, but its results are nearly identical to C6CHL_0607's. Continuing it would mostly repeat C6CHL_0607.
- **D13C6_PLANK: skip.** It has the worst nitrate in the group.

A caveat: 2005 costs only partly predict later years, so differences of about 0.05 in 2005 cost should be treated as ties.

## Where this leaves the ranking

1. D13 (and D12 as a near-duplicate)
2. C6CHL_0607 and C6CHL_0207
3. OPTUNA_66
4. Not continuing: OPTUNA_76, V2_135
5. Pending 2006: D13C6_CHL, D13C6_RECYC

Still to do: the 2007 forcing comparison, the 2006 continuations of the two D13C6 runs, and the remaining planned runs.
