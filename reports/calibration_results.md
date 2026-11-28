# Calibration experiment

Base model: ridge on 21 features, trained on the other cases. For each held-out case, k runs with measured VB are used to correct the predictions; MAE is measured on the case's remaining runs, before and after, on the SAME runs. Averaged over 50 random choices of calibration runs, then over cases (each case counts once).

Cases used (at least 8 labelled runs): [1, 2, 3, 9, 10, 11, 12, 13] (8 of 16).

**Scenario `simulated_shift` is artificial.** Each channel gets a random gain between 0.7 and 1.3 and an offset of up to 0.5 x the channel's typical spread. These numbers are my choice; a real second machine could differ by more or less and in other ways. Treat that scenario as a test of the method, not as evidence about real machines.

Not tested: calibration from unlabelled readings only, and any real second machine.

## Scenario: real

| k | mode | MAE_before | MAE_after | reduction_pct | cases_improved | n_cases |
|---|---|---|---|---|---|---|
| 1 | linear | 0.088 | 0.107 | -21.11 | 1 | 8 |
| 1 | offset | 0.088 | 0.107 | -21.11 | 1 | 8 |
| 2 | linear | 0.089 | 0.091 | -2.397 | 1 | 8 |
| 2 | offset | 0.089 | 0.093 | -4.234 | 1 | 8 |
| 3 | linear | 0.088 | 0.083 | 6.159 | 4 | 8 |
| 3 | offset | 0.088 | 0.087 | 1.504 | 2 | 8 |
| 5 | linear | 0.091 | 0.076 | 16.178 | 7 | 8 |
| 5 | offset | 0.091 | 0.083 | 8.486 | 4 | 8 |

## Scenario: simulated_shift

| k | mode | MAE_before | MAE_after | reduction_pct | cases_improved | n_cases |
|---|---|---|---|---|---|---|
| 1 | linear | 0.162 | 0.112 | 30.498 | 7 | 8 |
| 1 | offset | 0.162 | 0.112 | 30.498 | 7 | 8 |
| 2 | linear | 0.161 | 0.099 | 38.855 | 7 | 8 |
| 2 | offset | 0.161 | 0.101 | 37.396 | 7 | 8 |
| 3 | linear | 0.161 | 0.093 | 42.346 | 8 | 8 |
| 3 | offset | 0.161 | 0.097 | 39.692 | 7 | 8 |
| 5 | linear | 0.158 | 0.086 | 45.599 | 8 | 8 |
| 5 | offset | 0.158 | 0.094 | 40.596 | 7 | 8 |

`reduction_pct` is the drop in MAE relative to no calibration. `cases_improved` counts how many of the cases got better. With few cases and few runs per case, small differences are noise.
