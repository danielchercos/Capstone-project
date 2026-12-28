"""Extra test statistics for the capstone deck and guide.

Rebuilds the same time-ordered split as processed_data_histgb.ipynb, loads the
saved pipeline of the newest run, and reports the numbers a reader needs to
judge a prediction: the full error table at the chosen cut, lift at the top of
the ranking, calibration slope and intercept, Brier skill, net benefit, the
bootstrap intervals, the gain over a plain logistic model, and ROC-AUC by
posting year.

Run:  python extra_test_stats.py
Writes: output/extra_test_stats/stats.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "raw" / "processed_data.csv"
OUT = PROJECT_DIR / "output" / "extra_test_stats"
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "overall_status"
POSITIVE = "NOT COMPLETED"
NUM_COLS = ["min_age"]
CAT_COLS = [
    "study_type", "phase", "interventions", "sex",
    "condition_category", "sponsor_type", "country_region",
]
TEST_SIZE = 0.2
SEED = 42
N_SPLITS = 5
COST_MISS = 5
CUT_GRID = np.round(np.arange(0.01, 0.996, 0.01), 2)

# --- same rows, same order as the notebook ----------------------------------
raw = pd.read_csv(DATA_PATH, na_values=["", "NA", "NaN"])
for col in CAT_COLS:
    raw[col] = raw[col].astype("object")

df = raw.dropna(subset=[TARGET]).reset_index(drop=True)
df["_t"] = pd.to_datetime(df["first_posted_date"], errors="coerce")
df = df.sort_values("_t").drop(columns="_t").reset_index(drop=True)

X = df[NUM_COLS + CAT_COLS]
y = (df[TARGET].astype(str) == POSITIVE).astype(int).to_numpy()
cut = int(len(df) * (1 - TEST_SIZE))
X_train, X_test = X.iloc[:cut], X.iloc[cut:]
y_train, y_test = y[:cut], y[cut:]

runs = sorted((PROJECT_DIR / "output").glob("processed_data_histgb_*"))
model_path = runs[-1] / "model" / "model.joblib"
pipe = joblib.load(model_path)["pipeline"]
proba = pipe.predict_proba(X_test)[:, 1]

# --- threshold: choose it on out-of-fold training scores, then freeze it ----
tscv = TimeSeriesSplit(n_splits=N_SPLITS)
y_train_arr = np.asarray(y_train)
oof = np.full(len(X_train), np.nan)
for tr, va in tscv.split(X_train, y_train):
    fold_pipe = clone(pipe).fit(X_train.iloc[tr], y_train[tr])
    oof[va] = fold_pipe.predict_proba(X_train.iloc[va])[:, 1]
oof_mask = ~np.isnan(oof)
y_oof, p_oof = y_train_arr[oof_mask], oof[oof_mask]

costs = {}
for c in CUT_GRID:
    flagged = p_oof >= c
    fp_c = int((flagged & (y_oof == 0)).sum())
    fn_c = int((~flagged & (y_oof == 1)).sum())
    costs[float(c)] = fp_c + COST_MISS * fn_c
CUT = float(min(costs, key=costs.get))

n = len(y_test)
prev = float(y_test.mean())
res = {
    "model": str(model_path.relative_to(PROJECT_DIR)),
    "frozen_cut": CUT,
    "threshold_selection": {
        "method": "minimum expected cost (FP + 5*FN) on pooled out-of-fold TimeSeriesSplit scores",
        "n_oof_rows": int(oof_mask.sum()),
        "n_oof_failures": int(y_oof.sum()),
        "oof_auc_pooled": float(roc_auc_score(y_oof, p_oof)),
        "oof_cost": int(costs[CUT]),
        "formula_cut": float(1 / (1 + COST_MISS)),
    },
    "n_test": int(n),
    "n_failures": int(y_test.sum()),
    "prevalence": prev,
    "auc": float(roc_auc_score(y_test, proba)),
    "ap": float(average_precision_score(y_test, proba)),
    "brier": float(brier_score_loss(y_test, proba)),
}

# --- error table at the chosen cut ------------------------------------------
flag = proba >= CUT
tn, fp, fn, tp = confusion_matrix(y_test, flag).ravel()
sens = tp / (tp + fn)
spec = tn / (tn + fp)
prec = tp / (tp + fp)
res["cut"] = {
    "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    "flagged": int(flag.sum()),
    "sensitivity": float(sens), "specificity": float(spec),
    "precision": float(prec), "npv": float(tn / (tn + fn)),
    "balanced_accuracy": float((sens + spec) / 2),
    "mcc": float(matthews_corrcoef(y_test, flag)),
    "f1": float(f1_score(y_test, flag)),
    "nne": float(1 / prec),
    "cost": int(fp + COST_MISS * fn),
}

# --- lift at the top of the ranking -----------------------------------------
order = np.argsort(-proba)
for share in (0.05, 0.10, 0.20):
    k = int(round(n * share))
    top = y_test[order[:k]]
    res[f"top_{int(share * 100)}pct"] = {
        "k": k,
        "precision": float(top.mean()),
        "lift": float(top.mean() / prev),
        "recall": float(top.sum() / y_test.sum()),
        "caught": int(top.sum()),
    }

# --- skill over the base rate -----------------------------------------------
res["base_brier"] = float(prev * (1 - prev))
res["brier_skill"] = float(1 - res["brier"] / res["base_brier"])

# --- calibration slope and intercept ----------------------------------------
p = np.clip(proba, 1e-6, 1 - 1e-6)
logit = np.log(p / (1 - p)).reshape(-1, 1)
cal = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y_test)
res["calibration"] = {
    "slope": float(cal.coef_[0][0]),
    "intercept": float(cal.intercept_[0]),
}

# --- net benefit (decision curve) -------------------------------------------
nb = {}
for pt in (0.05, 0.10, 0.15, 0.20, 0.30):
    f = proba >= pt
    tp_t = int((f & (y_test == 1)).sum())
    fp_t = int((f & (y_test == 0)).sum())
    w = pt / (1 - pt)
    nb[str(pt)] = {
        "model": float(tp_t / n - fp_t / n * w),
        "all": float(prev - (1 - prev) * w),
        "none": 0.0,
    }
res["net_benefit"] = nb
f = proba >= CUT
tp_c = int((f & (y_test == 1)).sum())
fp_c = int((f & (y_test == 0)).sum())
w_c = CUT / (1 - CUT)
res["net_benefit_at_cut"] = {
    "cut": CUT,
    "model": float(tp_c / n - fp_c / n * w_c),
    "all": float(prev - (1 - prev) * w_c),
    "none": 0.0,
}

# --- bootstrap intervals ----------------------------------------------------
rng = np.random.default_rng(SEED)
draws = {k: [] for k in ("auc", "ap", "brier", "f1", "recall")}
for _ in range(2000):
    i = rng.integers(0, n, n)
    if np.unique(y_test[i]).size < 2:
        continue
    draws["auc"].append(roc_auc_score(y_test[i], proba[i]))
    draws["ap"].append(average_precision_score(y_test[i], proba[i]))
    draws["brier"].append(brier_score_loss(y_test[i], proba[i]))
    draws["f1"].append(f1_score(y_test[i], proba[i] >= CUT))
    draws["recall"].append(recall_score(y_test[i], proba[i] >= CUT))
res["ci"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
             for k, v in draws.items()}

# --- paired comparison with a plain logistic regression --------------------
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), NUM_COLS),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]), CAT_COLS),
])
logit_model = Pipeline([("prep", pre), ("model", LogisticRegression(C=1.0, max_iter=2000))])
logit_model.fit(X_train, y_train)
proba_log = logit_model.predict_proba(X_test)[:, 1]

rng = np.random.default_rng(SEED + 1)
diff_auc, diff_ap = [], []
for _ in range(2000):
    i = rng.integers(0, n, n)
    if np.unique(y_test[i]).size < 2:
        continue
    diff_auc.append(roc_auc_score(y_test[i], proba[i]) - roc_auc_score(y_test[i], proba_log[i]))
    diff_ap.append(
        average_precision_score(y_test[i], proba[i])
        - average_precision_score(y_test[i], proba_log[i])
    )
res["vs_logistic"] = {
    "auc": float(roc_auc_score(y_test, proba_log)),
    "auc_diff": float(res["auc"] - roc_auc_score(y_test, proba_log)),
    "auc_diff_ci": [float(np.percentile(diff_auc, 2.5)), float(np.percentile(diff_auc, 97.5))],
    "ap_diff": float(res["ap"] - average_precision_score(y_test, proba_log)),
    "ap_diff_ci": [float(np.percentile(diff_ap, 2.5)), float(np.percentile(diff_ap, 97.5))],
}

# --- ROC-AUC by posting year on the test rows ------------------------------
years = pd.to_datetime(df["first_posted_date"], errors="coerce").iloc[cut:].dt.year.to_numpy()
by_year = {}
for yr in sorted({int(v) for v in years if not np.isnan(v)}):
    m = years == yr
    if m.sum() < 200 or y_test[m].sum() < 20:
        continue
    by_year[str(yr)] = {
        "n": int(m.sum()),
        "failures": int(y_test[m].sum()),
        "auc": float(roc_auc_score(y_test[m], proba[m])),
    }
res["by_year"] = by_year

# --- inputs present ---------------------------------------------------------
res["coverage_all"] = float(X.notna().all(axis=1).mean())
res["coverage_test"] = float(X_test.notna().all(axis=1).mean())

with open(OUT / "stats.json", "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=2)

print(json.dumps(res, indent=2))
print("\nSaved:", OUT / "stats.json")
