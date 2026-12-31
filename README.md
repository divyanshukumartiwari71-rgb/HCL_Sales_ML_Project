# HCL Sales Intelligence & Revenue Forecasting

Major Machine Learning Capstone Project — **Deal Win/Loss Prediction (`deal_won`) & Final Revenue Forecasting (`final_deal_revenue`)** — implemented as a modular, reproducible, independently audited Python and Jupyter pipeline.

> **Status:** All models frozen | Independent read-only validation audit complete | Companion notebook executed (`102 / 102 PASS`, `0 FAIL`) | Final DOCX & PDF reports generated.

---

## Project Overview

This project builds and rigorously evaluates a two-target Machine Learning workflow for a global B2B enterprise software vendor's Revenue Operations (RevOps) and Finance teams:

1. **Classification (`deal_won`):** Predicts whether an opportunity is `Won` or `Lost`, with focused evaluation on **Partner** and **Event** channels.
2. **Regression (`final_deal_revenue`):** Forecasts expected realized deal revenue on the **all-deals** scope (primary benchmark) to replace Finance's flat win-rate heuristic, supplemented by a separate **Won-only** diagnostic.

---

## Business Problem

- **RevOps Pipeline Forecasting:** Forecast accuracy degraded sharply on **Partner** and **Event** sourced deals even though the CRM's native probability-to-close score (calibrated mainly on Inbound and Outbound deals) continued reporting stable intervals.
- **Finance Revenue Guidance:** Multiplying quoted deal amount by a flat win-rate ignored competitive discounting and contributed to two consecutive quarters of guidance misses.
- **Note on CRM Baseline:** No CRM native probability-to-close column exists in `sales_deals_revenue.csv`, so this project does **not** claim to have beaten the CRM baseline.

---

## Objectives

1. Audit the raw CRM export end-to-end (missingness, currency text, mixed dates, casing/typos, impossible values, duplicates).
2. Clean and reconcile data with zero target leakage and train-only imputation/scaling inside scikit-learn `Pipeline` objects.
3. Engineer derived features (`days_since_reference`; notebook ratio, quantile bin, and interaction features).
4. Train and evaluate all **six required algorithms** across classification and regression targets.
5. Compare classifiers on Accuracy, Precision, Recall, F1, and ROC-AUC, and regressors on R², RMSE, and MAE.
6. Address mild class imbalance (`1.30:1`) using `class_weight='balanced'`, PR curves, and exploratory threshold analysis.
7. Tune Random Forest models via 5-fold `GridSearchCV`.
8. Deliver plain-language business recommendations, an independent validation audit, and an honest gap analysis against stretch targets.

---

## Dataset Description

- **File:** `sales_deals_revenue.csv` (described in `report/sales_Project_Brief.docx` as a synthetic B2B CRM capstone dataset).
- **Shape:** `5,566` raw rows × `25` columns → **`5,500` unique rows** after removing `66` exact duplicates (`1.19%`).
- **Targets:** `deal_won` (`Lost`: `3,106` / `56.47%`; `Won`: `2,394` / `43.53%`) and `final_deal_revenue` (continuous, `0.00` to `1,460,071.65`).
- **Key anomalies handled:** Currency-formatted strings (`$` and `INR` sharing the same empirical scale — no unsupported FX conversion), `313` ambiguous date strings preserved in `outputs/metrics/ambiguous_dates_audit.csv`, casing/whitespace standardization (preserving `BFSI`), `lead_source` typos (`Outboud`/`Referal`), negative impossible values replaced with `NaN`, and `1,645` Won/Lost revenue inconsistencies retained and flagged (`flag_revenue_outcome_inconsistent`, excluded from model features).
- **Distribution Note:** Raw and processed CSV files are excluded from this public repository (`.gitignore`). Confirm sharing permissions before publishing datasets; keep them locally under `data/raw/` and `data/processed/` to re-run pipelines.
- **Notebook Demo Artifacts:** Q86 notebook demo saves (`outputs/metrics/nb_q86_*.joblib`) are local-only and excluded from Git so frozen models in `models/` remain untouched.

---

## Technologies Used

- **Language:** Python `3.14.10`
- **Data & Math:** `pandas 3.1.2`, `numpy 2.6.0`, `scipy 1.18.1`
- **Machine Learning:** `scikit-learn 1.10.0`, `joblib 1.6.0`
- **Visualization:** `matplotlib 3.11.2`, `seaborn 0.13.2`
- **Notebooks:** `jupyter 1.1.1`, `ipykernel 7.4.0`
- **Reports:** `python-docx`, `reportlab`, `pypdf`

---

## Six Required ML Algorithms

| Algorithm Family | Classification (`deal_won`) | Regression (`final_deal_revenue`) | Scaling |
| --- | --- | --- | --- |
| **Logistic Regression** | `LogisticRegression(max_iter=1000)` (+ `class_weight='balanced'`) | — | `StandardScaler` |
| **Linear Regression** | — | `LinearRegression()` | `StandardScaler` |
| **Decision Tree** | `DecisionTreeClassifier(max_depth=6)` | `DecisionTreeRegressor(max_depth=8)` | Unscaled |
| **Random Forest** | `RandomForestClassifier` (+ 5-fold `GridSearchCV`) | `RandomForestRegressor` (+ 5-fold `GridSearchCV`) | Unscaled |
| **K-Nearest Neighbours** | `KNeighborsClassifier(n_neighbors=5)` | `KNeighborsRegressor(n_neighbors=7)` | `StandardScaler` |
| **Naive Bayes** | `GaussianNB()` | — | `StandardScaler` |

All primary models use **18 strict pre-outcome features** (11 numeric, 7 categorical → 32 encoded columns), excluding `deal_id`, `sales_rep_id`, audit flags, cross-targets, and post-outcome-risk columns (`deal_stage`, `sales_cycle_days`, `customer_satisfaction_score`).

---

## Actual Model Results (Held-Out Test Set, `n = 1,100`)

### Classification (`deal_won`, default threshold `t = 0.5`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression (Balanced)** | 0.6109 | 0.5505 | 0.5804 | **0.5650** | **0.6723** | 0.6273 |
| Random Forest (Tuned) | 0.6064 | 0.5466 | 0.5637 | 0.5550 | 0.6480 | 0.5908 |
| Naive Bayes | 0.6191 | 0.5743 | 0.4843 | 0.5255 | 0.6456 | 0.6154 |
| Decision Tree | 0.5827 | 0.5215 | 0.5073 | 0.5143 | 0.6090 | 0.5214 |
| Logistic Regression | **0.6373** | 0.6183 | 0.4363 | 0.5116 | 0.6721 | 0.6272 |
| Voting Ensemble (LR+RF+NB) | 0.6318 | 0.6076 | 0.4363 | 0.5079 | 0.6621 | 0.6288 |
| KNN (`k=5`) | 0.5700 | 0.5068 | 0.4697 | 0.4875 | 0.5775 | 0.4907 |
| Random Forest | 0.6191 | 0.6119 | 0.3424 | 0.4391 | 0.6553 | 0.6032 |
| Dummy Majority Baseline | 0.5645 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.4355 |

- **5-fold train CV F1 (`LR Balanced`):** `0.5845 ± 0.0233`.
- **Channel breakdown (`LR Balanced`):** Inbound AUC `0.7264` | Referral `0.7105` | Outbound `0.6854` | **Partner `0.6282`** | **Event `0.5972`**.
- **Top permutation drivers:** `rep_experience_years` (`+0.0211`), `decision_maker_engagement_score` (`+0.0189`), `proposal_customization_score` (`+0.0100`), `num_meetings` (`+0.0068`), `competitor_involved` (`+0.0032`).

### Regression (`final_deal_revenue`)

**Primary — All Deals (`n = 5,500`; Test: `620` Lost, `480` Won):**

| Model | R² | RMSE | MAE |
| --- | ---: | ---: | ---: |
| **Random Forest Regressor (Tuned)** | **0.1473** | **272,334.22** | **219,279.49** |
| Random Forest Regressor | 0.1346 | 274,368.31 | 219,949.54 |
| Linear Regression | 0.0656 | 285,090.25 | 228,660.92 |
| KNN Regressor (`k=7`) | -0.0382 | 300,501.37 | 236,641.34 |
| Decision Tree Regressor | -0.0801 | 306,517.98 | 224,545.62 |
| Flat Win-Rate Heuristic (`wr=0.4350`) | -0.4258 | 352,161.21 | 249,246.23 |

**Supplementary Diagnostic — Won-Only Deals (`n = 2,394`, separate from primary benchmark):**

| Model | R² (Won-Only) | RMSE | MAE |
| --- | ---: | ---: | ---: |
| **Random Forest Regressor** | **0.9031** | **99,364.14** | **40,093.36** |
| Decision Tree Regressor | 0.8824 | 109,487.55 | 44,739.22 |
| KNN Regressor | 0.4652 | 233,489.52 | 188,293.52 |
| Linear Regression | 0.1554 | 293,416.41 | 181,069.48 |

### Honest Benchmark & Methodological Notes

- **Stretch target bars were NOT met** on the primary all-deals scope (Classification: Acc ≥ 80%, ROC-AUC ≥ 0.76, F1 ≥ 0.75; Regression: R² ≥ 0.65, RMSE ≤ 60,000).
- **CRM native baseline:** Not present in `sales_deals_revenue.csv` (**Not Comparable**).
- **Validation caveats:** Exploratory threshold `t = 0.4` (`F1 = 0.6249`, Q89) and KNN elbow `k` sweep (Q62) were evaluated on `X_test`; headline classification metrics use unbiased default `t = 0.5`. Full details are documented in `report/model_validation_audit.md`.
- **Executed Notebook:** `notebooks/sales_ML_Project_EXECUTED.ipynb` — **`102 / 102 PASS`, `0 FAIL`** (`20` embedded PNG charts, `14` HTML tables).

---

## Installation & Execution Instructions

```powershell
# 1. Clone repository & enter directory
git clone https://github.com/divyanshukumartiwari71-rgb/HCL_Sales_ML_Project.git
cd HCL_Sales_ML_Project

# 2. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Run modular pipelines (raw dataset must be placed in data/raw/sales_deals_revenue.csv)
python -m src.preprocessing
python -m src.classification
python -m src.regression
python -m src.predict

# 5. Open executed or original notebook
jupyter notebook notebooks/sales_ML_Project_EXECUTED.ipynb
```

---

## Project Folder Structure

```text
HCL_Sales_ML_Project/
├── data/
│   ├── raw/                  # Original raw dataset (read-only)
│   └── processed/            # Cleaned dataset (NaNs retained for train-only imputation)
├── notebooks/
│   ├── sales_ML_Project_QUESTIONS.ipynb
│   └── sales_ML_Project_EXECUTED.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── classification.py
│   ├── regression.py
│   ├── evaluation.py
│   └── predict.py
├── models/                   # 15 frozen serialized sklearn Pipelines (*.joblib)
├── outputs/
│   ├── graphs/               # 14 diagnostic PNG charts
│   ├── metrics/              # Evaluation CSVs, JSON summaries, audit files, test predictions
│   └── screenshots/
├── report/
│   ├── HCL_Sales_ML_Major_Project_Report.docx
│   ├── HCL_Sales_ML_Major_Project_Report.pdf
│   ├── project_requirements_audit.md
│   ├── model_validation_audit.md
│   ├── notebook_execution_summary.md
│   ├── final_project_completeness_audit.md
│   └── sales_Project_Brief.docx
├── config.py
├── requirements.txt
├── .gitignore
└── README.md
```
