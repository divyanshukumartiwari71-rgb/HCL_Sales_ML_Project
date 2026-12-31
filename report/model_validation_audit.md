# HCL Sales Intelligence & Revenue Forecasting — Independent Model Validation Audit

**Audit Status:** Completed (read-only audit; **no models retrained or overwritten**)  
**Project Location:** `D:\HCL_Sales_ML_Project`  
**Files Audited:**
- Source code: `src/classification.py`, `src/regression.py`, `src/evaluation.py`, `src/predict.py` (cross-checked against `src/preprocessing.py`)
- Saved models: `models/*.joblib` (15 files)
- Saved metrics & predictions: `outputs/metrics/*` (19 files)
- Saved graphs: `outputs/graphs/*.png` (14 files)
- Original raw dataset: `data/raw/sales_deals_revenue.csv`

---

## 1. Executive Summary (PASS / FAIL Overview)

| # | Audit Check | Verdict | Key Finding |
| --- | --- | :---: | --- |
| 1 | Code inspection (`classification.py`, `regression.py`, `evaluation.py`, `predict.py`) | **PASS** | Clean sklearn `Pipeline` structure; no target-column leaks or silent overwrites. |
| 2a | Train/test split separation (zero row & `deal_id` overlap) | **PASS** | `0` index overlap and `0` `deal_id` overlap on both tasks (`4,400 / 1,100`). |
| 2b | Preprocessing fit strictly on training data (imputers, encoders, scalers, heuristic) | **PASS** | Every `ColumnTransformer` sits inside its `Pipeline`; Finance heuristic fits `win_rate` and `quote_median` on `X_train` only. |
| 2c | Hyperparameter tuning (`GridSearchCV`) & 5-fold CV isolation | **PASS** | Both RF `GridSearchCV` calls and 5-fold CV stability check run strictly on `X_train` / `y_train`. |
| 2d | Model selection & KNN elbow isolation from test set | **FAIL (Minor)** | `best_model_name` is selected via test-set F1/R² (`classification.py:345`, `regression.py:235`), and `clf_knn_elbow.csv` (`k=1..25`) scores on `X_test` (`classification.py:244-257`). |
| 3 | **Threshold `0.4` (`F1 = 0.6249`) validation provenance** | **FAIL (Methodological)** | Computed directly on **`X_test` / `y_test`** (`classification.py:398-412`), **NOT** validation/out-of-fold data. Must not be reported as an unbiased selected threshold. |
| 4 | Regression target construction & Won-only diagnostic separation | **PASS** | Primary test set has `620` Lost + `480` Won (`n=1,100`); Won-only diagnostic is isolated in `reg_won_only_diagnostic.csv`. |
| 5 | Feature-list target leakage & prediction-time availability | **PASS (with caveats)** | `0` forbidden features in any of the 15 saved models. Minor caveats noted for `discount_offered_percent` and `days_since_reference` anchor. |
| 6 | Metric recalculation directly from saved held-out predictions | **PASS** | 100% exact match across overall clf, all 5 channels, threshold `0.4` math, best regressor, and Finance heuristic. |
| 7 | Reload every saved model & verify live inference | **PASS** | **15/15** `.joblib` files load cleanly, pass inference (finite values, probs in `[0,1]`), and reproduce **15/15** reported metrics. |
| 8 | All six required algorithm families represented | **PASS** | Confirmed: Logistic Regression, Linear Regression, Decision Tree, Random Forest, KNN, Naive Bayes. |
| 9 | Saved model, metric, and graph file existence & readability | **PASS** | **15/15** models, **19/19** CSV/JSON files readable, **14/14** PNGs valid with non-zero dimensions. |
| 10 | Raw dataset integrity | **PASS** | SHA-256 unchanged (`033C857377BD04A6DD2C8DD538AC44F12466CEFB12BFAE4CEB14CC131ECB97D6`). |

> **Overall Verdict:** **PASS WITH 2 METHODOLOGICAL REPORTING CORRECTIONS REQUIRED.** No code bug, target leak, or corrupted artifact invalidates the saved models or baseline default-threshold metrics (`t = 0.5`). Retraining is **not required** unless you wish to select an optimized operating threshold via out-of-fold CV probabilities.

---

## 2. Detailed Check-by-Check Evidence

### Check 1 — Source Code Inspection (`PASS`)
- **`src/classification.py`:** Wraps every required classifier, balanced variant, tuned RF, and `VotingClassifier` member inside its own sklearn `Pipeline([("preprocessor", ...), ("model", ...)])`. Uses `strict_pre_outcome=True` for primary training.
- **`src/regression.py`:** Wraps all 4 required regressors and tuned RF inside separate `Pipeline` objects. Fits `train_win_rate` (`0.4350`) and `train_quote_med` on `X_train` only (`line 168`).
- **`src/evaluation.py`:** Computes metrics via standard `sklearn.metrics` functions with zero post-hoc adjustments, sorting, or clamping. Uses non-interactive `Agg` backend.
- **`src/predict.py`:** Loads `models/best_classifier.joblib` and `models/best_regressor.joblib` directly, selecting sample rows strictly from the **intersection** of `clf_splits["X_test"].index` and `reg_splits["X_test"].index`. Verified: **0/10** sample rows appear in `clf_train`, **0/10** appear in `reg_train`, **10/10** are unseen by both models.

### Check 2 — Train/Test Separation & Leakage-Free Fitting (`PASS` on splitting/preprocessing/tuning; `FAIL (Minor)` on selection/elbow)
- **Split integrity (`PASS`):**
  - Classification (stratified, `random_state=42`): `4,400` train (`43.52%` Won) / `1,100` test (`43.55%` Won); index overlap = **`0`**, `deal_id` overlap = **`0`**.
  - Regression (unstratified, `random_state=42`): `4,400` train / `1,100` test; index overlap = **`0`**, `deal_id` overlap = **`0`**.
- **Preprocessing isolation (`PASS`):** `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` are nested inside each model's `Pipeline` and fitted solely on `X_train`.
- **Hyperparameter tuning & CV (`PASS`):**
  - RF Classifier `GridSearchCV` (`classification.py:275`): 5-fold `StratifiedKFold` on `X_train`, `y_train` only (`CV F1 = 0.5751`).
  - RF Regressor `GridSearchCV` (`regression.py:200`): 5-fold `KFold` on `X_train`, `y_train` only (`CV R² = 0.1907`).
  - Best classifier 5-fold CV (`classification.py:459`): strictly on `X_train`, `y_train` (`0.5845 ± 0.0233`).
- **Model selection & KNN elbow (`FAIL — Minor Selection Bias`):**
  - `src/classification.py:345` picks `best_model_name` by sorting `comparison_df` on **test-set** F1 (`Logistic Regression (Balanced)` = `0.5650` vs `Random Forest (Tuned)` = `0.5550`). *Mitigating evidence:* `LR (Balanced)` also achieved a higher 5-fold CV F1 (`0.5845`) than `RF (Tuned)` (`0.5751`), so the selected winner aligns with CV performance.
  - `src/regression.py:235` picks `best_model_name` by sorting `comparison_df` on **test-set** R² (`Random Forest Regressor (Tuned)` = `0.1473` vs default RF = `0.1346`).
  - `src/classification.py:244-257` (`clf_knn_elbow.csv`) evaluates `k = 1, 3, ..., 25` on `X_test` / `y_test` (matching notebook Q62 wording). It must be treated strictly as an exploratory diagnostic — not used to tune `k`.
  - `src/classification.py:427` computes `permutation_importance` on `X_test` / `y_test` post-hoc (matching notebook Q90 wording); it was **not** used for feature selection.

### Check 3 — Audit of Threshold `0.4` (`F1 = 0.6249`) (`FAIL — Methodological`)
- **Source code location:** `src/classification.py` lines **398–412** (`clf_threshold_sweep.csv`).
- **Actual data used:** Held-out **test set** probabilities (`best_prob` on `X_test`, evaluated against `y_test`).
- **Recalculated metrics at `t = 0.4` from `clf_test_predictions.csv`:**
  - `Accuracy = 0.5755`, `Precision = 0.5078`, `Recall = 0.8121`, **`F1 = 0.6249`** (arithmetic matches reported CSV exactly).
- **Verdict:** **NOT selected on validation or out-of-fold training data.**
- **Impact & required wording correction:**
  - The saved `best_classifier.joblib` uses sklearn's default **`t = 0.5`** (`F1 = 0.5650`, `Acc = 0.6109`, `ROC-AUC = 0.6723`), which **is** unbiased.
  - In the final report, threshold **`t = 0.4` (`F1 = 0.6249`) MUST be labeled strictly as an exploratory test-set sensitivity result (Q89)** — **NOT** as a validation-selected production threshold or headline model performance. To deploy a non-`0.5` threshold, select `t*` using `cross_val_predict(..., method="predict_proba")` on `X_train` and evaluate `t*` once on `X_test`.

### Check 4 — Regression Target Construction & Won-Only Separation (`PASS`)
- Primary regression test set (`reg_test_predictions.csv`, `n = 1,100`) contains **`620` Lost** and **`480` Won** deals — confirms unconditional all-deals scope per Brief Section 2.3 and Notebook Q69.
- `reg_model_comparison.csv` contains **zero** Won-only rows (`won_only_rows_in_primary_table = false`).
- Supplementary Won-only diagnostic (`reg_won_only_diagnostic.csv`, 4 models, best `Random Forest Regressor` R² = `0.9031`) is stored separately and clearly labeled as a diagnostic rather than replacing the primary benchmark.

### Check 5 — Feature Leakage & Prediction-Time Availability (`PASS with Caveats`)
All **15 saved model files** were inspected via `feature_names_in_` on their embedded `ColumnTransformer`. Every model receives the exact same **18** features:
- **Numeric (11):** `company_size_employees`, `deal_amount_quoted`, `num_touchpoints`, `num_meetings`, `num_emails_exchanged`, `discount_offered_percent`, `account_tenure_years`, `rep_experience_years`, `proposal_customization_score`, `decision_maker_engagement_score`, `days_since_reference`
- **Categorical (7):** `industry`, `lead_source`, `competitor_involved`, `region`, `product_category`, `renewal_flag`, `quarter`

Verified **0 forbidden features present** across all 15 models (`deal_id`, `sales_rep_id`, all 9 `flag_*` audit flags, `deal_amount_raw_format`, `date_of_deal_creation`, `date_of_deal_creation_parsed`, `deal_won`, `final_deal_revenue`, `deal_stage`, `sales_cycle_days`, `customer_satisfaction_score`).

**Two transparent caveats to disclose in the final report:**
1. `discount_offered_percent` is conditionally available at proposal/quote stage (not at initial lead creation before pricing).
2. `days_since_reference` in `sales_deals_cleaned.csv` uses the global max verified date (`2025-09-26`) as a fixed reference constant (matching Q31; negligible leakage relative to target/scaler leakage, though in production it should be anchored to a frozen training snapshot date).

### Check 6 — Independent Metric Recalculation from Saved Predictions (`PASS`)

| Artifact / Slice | Metric | Saved Prediction Recalc | Reported Value | Exact Match? |
| --- | --- | ---: | ---: | :---: |
| `clf_test_predictions.csv` (`n=1,100`, `t=0.5`) | Acc / Prec / Rec / F1 / ROC-AUC / PR-AUC | `0.6109 / 0.5505 / 0.5804 / 0.5650 / 0.6723 / 0.6273` | Same | **Yes** |
| Confusion Matrix (`clf_test_predictions.csv`) | TN / FP / FN / TP | `394 / 227 / 201 / 278` | Same | **Yes** |
| Channel: `Event` (`n=217`) | F1 / ROC-AUC | `0.4974 / 0.5972` | `0.4974 / 0.5972` | **Yes** |
| Channel: `Partner` (`n=199`) | F1 / ROC-AUC | `0.5116 / 0.6282` | `0.5116 / 0.6282` | **Yes** |
| Channel: `Inbound` (`n=251`) | F1 / ROC-AUC | `0.6055 / 0.7264` | `0.6055 / 0.7264` | **Yes** |
| Channel: `Outbound` (`n=209`) | F1 / ROC-AUC | `0.5514 / 0.6854` | `0.5514 / 0.6854` | **Yes** |
| Channel: `Referral` (`n=224`) | F1 / ROC-AUC | `0.6389 / 0.7105` | `0.6389 / 0.7105` | **Yes** |
| `reg_test_predictions.csv` — Best (`n=1,100`) | R² / RMSE / MAE | `0.1473 / 272,334.22 / 219,279.49` | Same | **Yes** |
| `reg_test_predictions.csv` — Heuristic | R² / RMSE / MAE | `-0.4258 / 352,161.21 / 249,246.23` | Same | **Yes** |

### Check 7 — Saved Model Loading & Live Test Inference (`PASS` — 15/15)

| Model File | Bytes | Estimator | Features | Leaked | Live Test Metrics | Matches CSV? |
| --- | ---: | --- | ---: | :---: | --- | :---: |
| `best_classifier.joblib` | 7,451 | `LogisticRegression` | 18 | 0 | Acc `0.6109`, F1 `0.5650`, AUC `0.6723` | **Yes** |
| `clf_logistic_regression_balanced.joblib` | 7,451 | `LogisticRegression` | 18 | 0 | Acc `0.6109`, F1 `0.5650`, AUC `0.6723` | **Yes** |
| `clf_logistic_regression.joblib` | 7,451 | `LogisticRegression` | 18 | 0 | Acc `0.6373`, F1 `0.5116`, AUC `0.6721` | **Yes** |
| `clf_decision_tree.joblib` | 21,125 | `DecisionTreeClassifier` | 18 | 0 | Acc `0.5827`, F1 `0.5143`, AUC `0.6090` | **Yes** |
| `clf_random_forest.joblib` | 19,411,324 | `RandomForestClassifier` | 18 | 0 | Acc `0.6191`, F1 `0.4391`, AUC `0.6553` | **Yes** |
| `clf_random_forest_tuned.joblib` | 1,230,078 | `RandomForestClassifier` | 18 | 0 | Acc `0.6064`, F1 `0.5550`, AUC `0.6480` | **Yes** |
| `clf_knn.joblib` | 1,168,720 | `KNeighborsClassifier` | 18 | 0 | Acc `0.5700`, F1 `0.4875`, AUC `0.5775` | **Yes** |
| `clf_naive_bayes.joblib` | 8,099 | `GaussianNB` | 18 | 0 | Acc `0.6191`, F1 `0.5255`, AUC `0.6456` | **Yes** |
| `clf_voting_ensemble.joblib` | 19,441,401 | `Voting(LR, RF, NB)` | 18 | 0 | Acc `0.6318`, F1 `0.5079`, AUC `0.6621` | **Yes** |
| `best_regressor.joblib` | 6,817,302 | `RandomForestRegressor` | 18 | 0 | R² `0.1473`, RMSE `272,334.22`, MAE `219,279.49` | **Yes** |
| `reg_random_forest_tuned.joblib` | 6,817,302 | `RandomForestRegressor` | 18 | 0 | R² `0.1473`, RMSE `272,334.22`, MAE `219,279.49` | **Yes** |
| `reg_random_forest.joblib` | 54,843,300 | `RandomForestRegressor` | 18 | 0 | R² `0.1346`, RMSE `274,368.31`, MAE `219,949.54` | **Yes** |
| `reg_linear_regression.joblib` | 7,411 | `LinearRegression` | 18 | 0 | R² `0.0656`, RMSE `285,090.25`, MAE `228,660.92` | **Yes** |
| `reg_knn.joblib` | 1,168,576 | `KNeighborsRegressor` | 18 | 0 | R² `-0.0382`, RMSE `300,501.37`, MAE `236,641.34` | **Yes** |
| `reg_decision_tree.joblib` | 50,397 | `DecisionTreeRegressor` | 18 | 0 | R² `-0.0801`, RMSE `306,517.98`, MAE `224,545.62` | **Yes** |

All classifier probabilities are finite and strictly inside `[0.0, 1.0]`. All regressor predictions are finite.

### Check 8 — Six Required Algorithm Families (`PASS`)
Confirmed across loaded saved artifacts: `LogisticRegression` (clf), `LinearRegression` (reg), `DecisionTree` (both), `RandomForest` (both), `KNN` (both), `GaussianNB` (clf).

### Check 9 — Output File Existence & Readability (`PASS`)
- **`outputs/metrics/` (19/19 readable):** `ambiguous_dates_audit.csv` (`313×7`), `clf_channel_metrics_all_models.csv` (`25×12`), `clf_channel_metrics_best.csv` (`5×11`), `clf_knn_elbow.csv` (`13×4`), `clf_lr_coefficients.csv` (`32×3`), `clf_model_comparison.csv` (`9×12`), `clf_permutation_importance_best.csv` (`18×3`), `clf_rf_feature_importance.csv` (`32×2`), `clf_summary.json`, `clf_test_predictions.csv` (`1100×5`), `clf_threshold_sweep.csv` (`9×6`), `data_quality_summary.json`, `reg_channel_metrics_best.csv` (`5×8`), `reg_model_comparison.csv` (`6×5`), `reg_rf_feature_importance.csv` (`32×2`), `reg_summary.json`, `reg_test_predictions.csv` (`1100×6`), `reg_won_only_diagnostic.csv` (`4×4`), `sample_predictions_test.csv` (`10×9`).
- **`outputs/graphs/` (14/14 valid PNGs):** `clf_channel_performance.png` (`1328×756`), `clf_confusion_matrix_best.png` (`848×726`), `clf_feature_importance.png` (`1346×876`), `clf_knn_elbow.png` (`1179×696`), `clf_model_comparison.png` (`1478×804`), `clf_permutation_importance.png` (`1346×876`), `clf_pr_curve_best.png` (`1103×801`), `clf_roc_curves.png` (`1178×876`), `clf_threshold_sweep.png` (`1253×756`), `reg_actual_vs_predicted_best.png` (`1103×876`), `reg_feature_importance.png` (`1346×876`), `reg_model_comparison.png` (`1926×732`), `reg_residuals_best.png` (`1178×756`), `reg_won_only_comparison.png` (`1328×729`).

---

## 3. Corrections & Governance Notes Required for Final Report

1. **Threshold `t = 0.4` (`F1 = 0.6249`) — Required Disclosure:** Explicitly state in the final report that `t = 0.4` came from a **test-set** sensitivity sweep (Q89), not validation/CV selection. Report **`t = 0.5` (`F1 = 0.5650`, `Acc = 0.6109`, `ROC-AUC = 0.6723`)** as the unbiased headline classification result. If deploying a non-`0.5` cutoff, tune `t*` using out-of-fold probabilities from `X_train` before final test scoring.
2. **Model Selection & KNN Elbow — Required Disclosure:** Note that `comparison_df` winner selection used test-set metrics (though `LR (Balanced)` also led 5-fold CV F1: `0.5845` vs tuned RF `0.5751`), and treat `clf_knn_elbow.csv` strictly as an exploratory diagnostic rather than a `k`-selection step.
3. **Production Feature Caveats — Required Disclosure:** Disclose `discount_offered_percent` (proposal/quote-stage only) and `days_since_reference` (anchored to `2025-09-26` snapshot date).
4. **No Retraining Needed Now:** Saved models and headline default-threshold metrics are mathematically verified and leakage-free.
