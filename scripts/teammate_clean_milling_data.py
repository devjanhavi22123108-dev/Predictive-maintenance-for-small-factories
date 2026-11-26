from scipy.io import loadmat
import numpy as np
import pandas as pd

data = loadmat("mill.mat")
mill = data["mill"]

sensor_fields = [
    "smcAC", "smcDC",
    "vib_table", "vib_spindle",
    "AE_table", "AE_spindle",
]

rows = []
bad_sensor_rows = 0
missing_vb_runs = 0

for i in range(mill.shape[1]):
    run_data = mill[0, i]

    case_id = int(np.asarray(run_data["case"]).squeeze())
    run_id = int(np.asarray(run_data["run"]).squeeze())
    vb = float(np.asarray(run_data["VB"]).squeeze())

    if not np.isfinite(vb):
        missing_vb_runs += 1

    signals = {
        name: np.asarray(run_data[name], dtype=float).ravel()
        for name in sensor_fields
    }

    # Each sensor should have the same number of samples per run
    sample_counts = {len(signal) for signal in signals.values()}
    if len(sample_counts) != 1:
        raise ValueError(f"Sensor sample counts don't match in case {case_id}, run {run_id}")

    for sample_index in range(next(iter(sample_counts))):
        sensor_values = {
            name: signals[name][sample_index]
            for name in sensor_fields
        }

        # Skip a sample if any sensor value is missing or infinite
        if not all(np.isfinite(value) for value in sensor_values.values()):
            bad_sensor_rows += 1
            continue

        rows.append({
            "case": case_id,
            "run": run_id,
            "sample_index": sample_index,
            "VB": vb if np.isfinite(vb) else None,
            **sensor_values,
        })

cleaned = pd.DataFrame(rows)

cleaned.to_csv("clean_milling_data.csv", index=False)

print("Saved clean_milling_data.csv")
print("Rows saved:", len(cleaned))
print("Runs with missing VB labels:", missing_vb_runs)
print("Sensor rows skipped for missing/infinite readings:", bad_sensor_rows)
print("Columns:", list(cleaned.columns))
print(cleaned.head())