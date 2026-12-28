# Predicting Clinical Trial Completion in Infectious Diseases

A data-science capstone project on **52,630 public clinical trial records** from
ClinicalTrials.gov, posted between 2000 and 2025. The project asks one question:

> Can we rank trials by the chance that they stop early, using only facts known
> when the trial is first posted?

The work covers data cleaning, exploratory analysis, model comparison, a
time-ordered test, a cost-based alarm cut, and model interpretation.

**Use it as decision support, not as a verdict.** The score tells a reviewer
where to look first. It does not replace a reviewer.

## Key results

- **52,630** raw records became **38,274** concluded trials.
- **5,196** concluded trials stopped early (13.6%).
- Eight inputs known at first posting were used. Five model families were
  compared on five time-ordered folds. The selected model was
  **HistGradientBoosting** with 233 small trees.
- The newest 20% of trials (**7,655** rows, including **982** early stops) was
  held back and scored once, after the model and cut were frozen.
  - Test ROC-AUC: **0.744** (95% interval 0.726 to 0.761)
  - Test PR-AUC: **0.384** (base rate 0.145)
  - Brier score: **0.096** (base rate 0.112)
- The chosen cut is **0.13**. It was picked on out-of-fold training scores with
  one cost rule: **one missed stop costs the same as five false alarms**.
- At the 0.13 cut on the test rows:
  - **666 of 982** early stops caught (67.8%)
  - **1,969** false alarms (precision 25.3%)
  - **316** early stops missed
  - Total cost: **3,549**. Net benefit: **0.049**.

## Repository layout

```text
.
├── Data cleaning and EDA.ipynb      # cleaning, target, EDA, four EDA figures
├── processed_data_histgb.ipynb      # model comparison, tuning, test, charts
├── processed_data_xgboost.ipynb     # alternative XGBoost model run
├── extra_test_stats.py              # extra test statistics and intervals
├── requirements.txt                 # Python package versions
├── data/
│   └── raw/
│       ├── who_clinical_trials_infectious_2000_2025.csv
│       └── processed_data.csv       # cleaned table used by the model
├── output/
│   ├── figures/                     # four EDA figures
│   ├── processed_data_histgb_<timestamp>/
│   └── extra_test_stats/stats.json
├── notebooks/
│   └── infectious-disease-and-vaccine-trials.pptx
├── presentation/
│   └── Capstone presentation file.pptx
├── LICENSE
└── README.md
```

| Path | What it contains |
| --- | --- |
| `Data cleaning and EDA.ipynb` | Loads the raw extract, cleans fields, builds the binary target and input columns, explores the cohort, and saves the cleaned table and four EDA figures. |
| `processed_data_histgb.ipynb` | Compares the five model families, runs rolling-origin cross-validation and tuning, scores the final test set, and saves figures, metrics, and the fitted model pipeline. |
| `processed_data_xgboost.ipynb` | Alternative XGBoost model run, kept for the model comparison history. |
| `extra_test_stats.py` | Loads the saved model pipeline and test data. Writes bootstrap intervals, top-k results, calibration, net benefit, regional and disease AUC, and the logistic comparison. |
| `requirements.txt` | Python package versions for the cleaning, modelling, plotting, and notebook environment. |
| `data/raw/who_clinical_trials_infectious_2000_2025.csv` | Raw registry extract: 52,630 rows and 15 columns (27 MB). |
| `data/raw/processed_data.csv` | Cleaned modelling table: 38,274 rows and 18 columns. |
| `output/figures/` | The four EDA charts: disease mix, sponsor by region, trial volume by year, and completion heatmap. |
| `output/processed_data_histgb_<timestamp>/` | Saved HistGradientBoosting runs. Each run holds `figures/`, `metrics/`, and `model/model.joblib`. The latest run is `output/processed_data_histgb_20261216-020153/`. |
| `output/extra_test_stats/stats.json` | Main test metrics, intervals, net benefit, and subgroup results. |
| `notebooks/infectious-disease-and-vaccine-trials.pptx` | Earlier 37-slide background deck on infectious disease and vaccine trials. |
| `presentation/Capstone presentation file.pptx` | Final 17-slide balanced presentation in PowerPoint. It tells the story and shows the method, results, and limits. |
| `LICENSE` | MIT License text for this repository. |

Older runs in `output/` are kept for the model comparison and tuning history
(Random Forest and XGBoost runs, plus earlier HistGradientBoosting runs).

## How to run it

The project uses Python 3.12.7. The package versions are pinned in
`requirements.txt`.

### Setup

From the repository root:

```bash
# Create and activate a new environment (Windows Git Bash)
python -m venv .venv
source .venv/Scripts/activate

# Install the required packages
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1` instead of the `source` line.

### Run

```bash
# Start JupyterLab
python -m jupyter lab

# Rebuild the extra test statistics (after the model run exists)
python extra_test_stats.py
```

Run `Data cleaning and EDA.ipynb` first. It creates the cleaned table used by
`processed_data_histgb.ipynb`. Then run `processed_data_histgb.ipynb` for the
main model. `processed_data_xgboost.ipynb` is an optional alternative model
run. The model notebooks write new timestamped runs under `output/`. The script
`extra_test_stats.py` reads the latest saved model run and writes
`output/extra_test_stats/stats.json`.

The reported run used random seed 42, a time-ordered 80/20 split, five
rolling-origin folds, and one final test score at the frozen 0.13 cut.

## Data and method in brief

The raw table holds public trial records from ClinicalTrials.gov with fields
such as status, phase, condition, sponsor, study type, sex, age range, and
countries. The cleaning step keeps concluded trials and builds a binary target:
finished or stopped early. It drops identifiers, titles, and links. It adds
condition area, sponsor type, world region, country count, and a multinational
flag.

The data is split by first posting date. Older rows train and validate the
model through rolling-origin folds. The newest rows form the final test set.
Missing values and category encoding are fit inside each training fold only, so
test rows do not leak into training. The alarm cut is chosen before the test
set is opened.

## Limits

- **One registry and one time split.** The study uses one ClinicalTrials.gov
  extract and tests on its newest rows. It has not been checked on a second
  registry or on later years.
- **Only facts known at first posting.** The model cannot see enrollment speed,
  funding, site count, safety stops, or changes made after the trial starts.
- **The score ranks, it does not decide.** A high score is a reason to look
  closer, not proof that a trial will stop.
- **The 5-to-1 cost ratio is an assumption.** A different cost ratio moves the
  best cut. Confirm the ratio with the people who will use the tool.
- **Small groups are weaker.** Results are less firm for small groups such as
  malaria trials and trials in Sub-Saharan Africa.

## Author

**Daniel H. Chercos** · Neuefishe – SPICED · Capstone project · December 2026

## Licence and data use

The repository uses the **MIT License**. See `LICENSE` for the full text and
copyright notice. Copyright (c) 2026 Daniel H. Chercos.

The trial records come from ClinicalTrials.gov. The MIT License covers the
project code and documentation, not the source registry data. Check the
ClinicalTrials.gov terms and citation guidance before you reuse or redistribute
the data.
