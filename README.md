# CNC Tool-Wear Estimation and Monitoring Dashboard

A college project that estimates CNC milling tool flank wear (VB, in mm) from recorded sensor measurements and presents the results in an interactive monitoring dashboard.

## What the project currently does

- Uses the NASA milling wear dataset, collected on one CNC machine.
- Processes six sensor channels into run-level features.
- Trains and evaluates models to estimate tool flank wear.
- Includes saved model outputs, evaluation reports, and held-out demo predictions.
- Provides a Streamlit dashboard for monitoring tool wear, reviewing individual tools, comparing estimates with measurements, and exploring a small calibration experiment.

**Important scope note:** the available NASA data represents one machine. The calibration lab uses different tools/runs from that same machine. It is not a real second-machine experiment and does not establish cross-machine generalisation. The dashboard replays recorded data; it is not connected to a live CNC machine and does not forecast remaining tool life.

## Dashboard preview and features

The main dashboard is `dashboard/app.py` and has five sections:

1. **Overview** – select a replay run, see which tools need attention, view suggested actions, and download the action list.
2. **Fleet history** – compare tool wear/status across runs using a heatmap and inspect agreement between estimated and measured status.
3. **Tool detail** – inspect one tool's estimated and measured wear, cutting conditions, run history, and suggested action.
4. **How accurate is it?** – view model error, estimated-versus-measured plots, error by wear level, and example decision-threshold results.
5. **Under the hood** – explore the same-machine calibration experiment and, if the original raw `.mat` file is available, inspect sensor signals.

The Watch and Replace thresholds are adjustable examples, not engineering limits supplied by the dataset. Suggested actions are simple project-team decision-support rules, not validated machine-control instructions.

## Run the dashboard (Windows)

Open a terminal in the project folder — the folder containing `README.md` — and run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run dashboard/app.py
```

If PowerShell blocks activation, run this once in that terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Streamlit will print a local URL, usually `http://localhost:8501`. Open that URL in your browser. Keep the terminal running while you use the dashboard; press `Ctrl+C` in the terminal to stop it.

If you already have a project virtual environment, activate it and run only:

```powershell
python -m pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Run the dashboard (macOS / Linux)

From the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Data needed

The main dashboard uses the included `dashboard/demo_predictions.csv`. The Overview, Fleet history, Tool detail, accuracy, and calibration sections should work without the original raw NASA `.mat` file.

The optional raw Sensor view requires:

```text
data/raw/nasa_original/mill.mat
```

That file is not included in this project package. If it is absent, the dashboard displays an explanatory message and the other sections remain available. The NASA dataset documentation PDF and data provenance notes are in `data/raw/`.

## Project structure

```text
CNC-Tool-Wear-Estimation/
├── dashboard/
│   ├── app.py                  # Main dashboard; run this file
│   ├── demo_predictions.csv    # Recorded held-out predictions used by dashboard
│   └── archive/                # Earlier dashboard versions, for reference only
├── data/
│   ├── raw/                    # Dataset documentation and provenance notes
│   └── processed/              # Extracted run-level data and model predictions
├── models/                     # Saved model artifact
├── reports/                    # Model, data-audit and calibration reports
├── src/                        # Data processing, modelling and dashboard logic
├── tests/                      # Automated tests
├── requirements.txt
└── README.md
```

## Verify the project

With the virtual environment activated and dependencies installed:

```bash
python -m unittest discover -s tests -t . -v
```

Or, if using pytest:

```bash
python -m pytest
```

## Interpretation and limitations

- Predictions in the dashboard are precomputed held-out estimates from the included demo CSV, not live model inference from a connected machine.
- The model estimates current flank wear after a recorded run; it does not predict remaining useful tool life.
- Performance is based on the available recorded dataset and should not be assumed to transfer to other machines, factories, or operating conditions.
- The dashboard's example thresholds and maintenance actions are for demonstration and need domain validation before any operational use.
- The raw sensor plot is optional and depends on the missing `mill.mat` file.

## Earlier dashboard versions

Earlier `app_v2.py` and `app_v3.py` files are retained under `dashboard/archive/` for reference. The single supported launch point for the current project is `dashboard/app.py`.
