# Baseline model results

Errors are in mm of flank wear VB (lower is better). R2: 1 = perfect, 0 = no better than guessing the average, negative = worse than that. Every run is predicted by a model that never saw its case (scheme `case`) or its cutting condition (scheme `condition`, stricter).

`run_number_only` and `time_only` are **benchmarks, not valid inputs**: they show what you get by simply counting runs, without any sensors. Models are untuned (defaults, seed 42).

## Held out by case: all 21 features vs benchmarks

| model | feature_set | MAE | RMSE | R2 |
|---|---|---|---|---|
| ridge | all_21 | 0.101 | 0.137 | 0.722 |
| linear | all_21 | 0.107 | 0.14 | 0.711 |
| gradient_boosting | all_21 | 0.142 | 0.209 | 0.35 |
| random_forest | all_21 | 0.145 | 0.213 | 0.327 |
| run_number_only | run | 0.168 | 0.229 | 0.225 |
| time_only | time | 0.172 | 0.238 | 0.162 |
| mean_baseline | none | 0.2 | 0.264 | -0.037 |

### MAE by feature set (held out by case)

| model | all_21 | current_6 | current_plus_settings_9 | sensors_18 |
|---|---|---|---|---|
| gradient_boosting | 0.142 | 0.171 | 0.107 | 0.154 |
| linear | 0.107 | 0.151 | 0.104 | 0.157 |
| random_forest | 0.145 | 0.167 | 0.121 | 0.147 |
| ridge | 0.101 | 0.147 | 0.098 | 0.145 |

## Held out by condition: all 21 features vs benchmarks

| model | feature_set | MAE | RMSE | R2 |
|---|---|---|---|---|
| ridge | all_21 | 0.121 | 0.152 | 0.656 |
| linear | all_21 | 0.129 | 0.16 | 0.623 |
| gradient_boosting | all_21 | 0.138 | 0.208 | 0.359 |
| random_forest | all_21 | 0.147 | 0.216 | 0.311 |
| run_number_only | run | 0.183 | 0.247 | 0.093 |
| time_only | time | 0.191 | 0.257 | 0.018 |
| mean_baseline | none | 0.2 | 0.264 | -0.034 |

### MAE by feature set (held out by condition)

| model | all_21 | current_6 | current_plus_settings_9 | sensors_18 |
|---|---|---|---|---|
| gradient_boosting | 0.138 | 0.186 | 0.11 | 0.155 |
| linear | 0.129 | 0.155 | 0.124 | 0.169 |
| random_forest | 0.147 | 0.18 | 0.128 | 0.15 |
| ridge | 0.121 | 0.157 | 0.109 | 0.16 |

## Where the best model errs (held out by case)

| model | case | n_runs | mean_VB | MAE |
|---|---|---|---|---|
| ridge | 1 | 13 | 0.308 | 0.106 |
| ridge | 2 | 13 | 0.266 | 0.109 |
| ridge | 3 | 14 | 0.25 | 0.074 |
| ridge | 4 | 7 | 0.28 | 0.164 |
| ridge | 5 | 6 | 0.36 | 0.078 |
| ridge | 6 | 1 | 0.0 | 0.02 |
| ridge | 7 | 7 | 0.211 | 0.039 |
| ridge | 8 | 5 | 0.308 | 0.133 |
| ridge | 9 | 9 | 0.333 | 0.094 |
| ridge | 10 | 10 | 0.302 | 0.049 |
| ridge | 11 | 20 | 0.287 | 0.074 |
| ridge | 12 | 12 | 0.312 | 0.058 |
| ridge | 13 | 13 | 0.652 | 0.193 |
| ridge | 14 | 7 | 0.486 | 0.172 |
| ridge | 15 | 6 | 0.423 | 0.147 |
| ridge | 16 | 3 | 0.42 | 0.088 |

Cases with very few runs (e.g. case 6 has one) give noisy per-case numbers.
