# Error analysis (post-hoc)

Best model so far: ridge on all 21 features, held out by case. Everything here was examined after seeing the results, so treat the explanations as hypotheses, not proof.

## 1. Error by true wear level

`bias` = mean(predicted - measured); negative means the model underpredicts.

| wear_level | n_runs | bias | MAE | mean_saturation |
|---|---|---|---|---|
| <=0.2 | 55 | 0.003 | 0.082 | 0.007 |
| 0.2-0.4 | 43 | 0.035 | 0.091 | 0.158 |
| 0.4-0.6 | 29 | 0.044 | 0.093 | 0.307 |
| 0.6-0.8 | 11 | -0.044 | 0.101 | 0.399 |
| >0.8 | 8 | -0.31 | 0.318 | 0.451 |

## 2. The DC current ceiling

In 40 of 146 runs at least 5% of the cutting readings of the DC motor current sit at its ceiling (>= 9.9). Spearman correlation of each feature with VB, by saturation:

| feature | heavily saturated (>= 70% at ceiling) | not saturated (< 5%) |
|---|---|---|
| smcDC_mean | 0.45 | 0.73 |
| smcAC_std | 0.01 | 0.71 |
| smcAC_p95 | 0.04 | 0.66 |
| AE_table_mean | 0.06 | 0.57 |
| AE_spindle_p95 | 0.01 | 0.59 |
| vib_spindle_mean | -0.64 | -0.6 |

Group sizes: heavily saturated (>= 70% at ceiling): 21 runs; not saturated (< 5%): 106 runs.

Caution: small groups, correlations pooled across cases, and I have not checked whether the saturated runs share cutting settings. So this is consistent with information being lost at high current, but does not prove it. A second candidate explanation is that there are very few high-wear runs to learn from.

## 3. Predictions below zero

Wear cannot be negative, so predictions can be forced to be at least 0. This is a physical rule and has no fitted parameter, but it was chosen after seeing the results.

| model | MAE_before | MAE_after_clip | negative_predictions |
|---|---|---|---|
| ridge | 0.1012 | 0.0973 | 12 |
| linear | 0.1067 | 0.1026 | 10 |
