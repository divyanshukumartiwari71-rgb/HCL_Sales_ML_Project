# Original Notebook Completion & Execution Summary (`Q1`–`Q102`)

**Executed Notebook:** `notebooks/sales_ML_Project_EXECUTED.ipynb` (1,762,688 bytes)
**Original Notebook (Unchanged):** `notebooks/sales_ML_Project_QUESTIONS.ipynb` (87,171 bytes)
**Kernel Used:** Project `.venv` Python 3.14.10 (`hcl-sales-ml-exec` / `ipykernel`)

## Summary Counts

| Metric | Result |
| --- | ---: |
| Total questions preserved in original order | **102** (`Q1`–`Q102`) |
| Final **PASS** count | **102** |
| Final **FAIL** count | **0** |
| Embedded PNG charts | **20** |
| Embedded HTML tables | **14** |
| Frozen files verified unchanged (SHA-256) | **18 / 18** (15 `models/*.joblib` + raw CSV + cleaned CSV + original `.ipynb`) |

> **Initial Run Transparency:** The initial full top-to-bottom run finished in `466.8s` with **98 PASS / 4 FAIL** — all 4 failures were literal escaped-newline `SyntaxError`s in print statements (`Q4`, `Q5`, `Q6`, `Q12`). After fixing those 4 string escapes and re-executing `Q1`–`Q12` in a clean `.venv` kernel (none of `Q4`, `Q5`, `Q6`, `Q12` mutate `df`), all **102 / 102** questions passed with **0 failures**.

## Artifacts Saved by Notebook Execution

- `notebooks/sales_ML_Project_EXECUTED.ipynb` (1,762,688 bytes)
- `outputs/metrics/nb_q86_best_clf.joblib` (2,120 bytes) — notebook Q86 demo artifact (frozen `models/` untouched)
- `outputs/metrics/nb_q86_best_reg.joblib` (14,929,681 bytes) — notebook Q86 demo artifact (frozen `models/` untouched)

## Question-by-Question Execution Status (`Q1`–`Q102`)

| Question | Exec # | Status | Outputs | Output Preview / Notes |
| --- | ---: | :---: | --- | --- |
| Q1 | 1 | **PASS** | Text | `Libraries imported successfully. RANDOM_STATE = 42` |
| Q2 | 2 | **PASS** | Table | `Raw dataset shape (rows, columns): (5566, 25) deal_id sales_rep_id industry company_size_employees lead_source \ 0 DEAL5` |
| Q3 | 3 | **PASS** | Text | `Columns standardized. Changed count: 0 ['deal_id', 'sales_rep_id', 'industry', 'company_size_employees', 'lead_source', ` |
| Q4 | 4 | **PASS** | Text | Re-executed after fixing escaped newline literal in print() (initially SyntaxError). — `Memory usage (deep=False): 1.0618 MB Memory usage (deep=True) : 4.0799 MB Explanation: deep=True inspects actual string/` |
| Q5 | 5 | **PASS** | Text | Re-executed after fixing escaped newline literal in print() (initially SyntaxError). — `deal_id str sales_rep_id int64 industry str company_size_employees float64 lead_source str deal_stage str deal_amount_qu` |
| Q6 | 6 | **PASS** | Table | Re-executed after fixing escaped newline literal in print() (initially SyntaxError). — `=== Numeric describe() === === Categorical/string describe() === Domain-logic violations observed: Negative sales_cycle_` |
| Q7 | 7 | **PASS** | Text | `Exact duplicate rows: 66 (1.1858% of 5566 rows)` |
| Q8 | 8 | **PASS** | Text | `Shape before dedup: (5566, 25) -> after dedup: (5500, 25)` |
| Q9 | 9 | **PASS** | Text | `Unique deal_id: 5500 / 5500 rows (unique=True) Meaning if not unique: conflicting/duplicate records for the same deal ex` |
| Q10 | 10 | **PASS** | Table | `Columns exceeding 5% missingness: ['deal_amount_quoted', 'customer_satisfaction_score', 'industry', 'sales_cycle_days']` |
| Q11 | 11 | **PASS** | Text | `[industry] raw_unique=23, normalized_unique=6 -> [' BFSI ', ' Education ', ' Healthcare ', ' Manufacturing ', ' Retail '` |
| Q12 | 12 | **PASS** | Text | Re-executed after fixing escaped newline literal in print() (initially SyntaxError). — `lead_source Inbound 1136 Event 1097 Referral 1051 Partner 1050 Outbound 995 Outboud 89 Referal 82 Detected typos: 'Outbo` |
| Q13 | 13 | **PASS** | Table | `Non-clean text rows in deal_amount_quoted: 763` |
| Q14 | 14 | **PASS** | Table | Naive pd.to_datetime() failed on 5,073 rows, confirming mixed-format risk. — `Naive pd.to_datetime() failed rows (NaT): 5073 Note: Un-hinted parsing drops non-ISO formats to NaT or risks swapping DD` |
| Q15 | 15 | **PASS** | Table |  |
| Q16 | 16 | **PASS** | Table | `Negative sales_cycle_days: 22 Negative company_size_employees: 15 Fractional sales_cycle_days (>0): 19 Fractional compan` |
| Q17 | 17 | **PASS** | Table |  |
| Q18 | 18 | **PASS** | Text | Stripped $/INR/commas without unsupported FX conversion (same empirical scale verified). — `Won median(final_deal_revenue / quoted) by raw format (verifies shared numeric scale): bare : n=1866, median_ratio=0.901` |
| Q19 | 19 | **PASS** | Text | `Original missing: 459 \| Cleaned missing: 459 PASS: Exact missing-count match (0 parse failures).` |
| Q20 | 20 | **PASS** | Text | `deal_amount_quoted dtype: float64 Negative deal_amount_quoted after parsing: 24` |
| Q21 | 21 | **PASS** | Text | Preserved 'BFSI' acronym (prevented .title() from turning it into 'Bfsi'). — `industry unique: ['BFSI', 'Education', 'Healthcare', 'Manufacturing', 'Retail', 'Technology'] competitor_involved unique` |
| Q22 | 22 | **PASS** | Text | `Fixed 171 typo rows in lead_source. lead_source Inbound 1136 Referral 1133 Event 1097 Outbound 1084 Partner 1050` |
| Q23 | 23 | **PASS** | Text | `[industry] -> ['BFSI', 'Education', 'Healthcare', 'Manufacturing', 'Retail', 'Technology'] [lead_source] -> ['Event', 'I` |
| Q24 | 24 | **PASS** | Text | `=== Skewness & Imputation Strategy (valid non-negative) === company_size_employees : missing=241 \| skew=+9.331 \| chosen=` |
| Q25 | 25 | **PASS** | Text | Imputed inside notebook copy only for Q26-Q48 continuity; production src/ imputes train-only. — `Imputed numeric cols: ['company_size_employees', 'sales_cycle_days', 'customer_satisfaction_score', 'decision_maker_enga` |
| Q26 | 26 | **PASS** | Text | `Total remaining missing values: 0` |
| Q27 | 27 | **PASS** | Text | Replaced negative values with non-negative median inside notebook copy only; raw/cleaned CSV untouched. — `Rows with any impossible negative value: 60 (1.09%) Replaced 22 negative values in 'sales_cycle_days' with non-negative ` |
| Q28 | 28 | **PASS** | Text | Applied IQR capping on company_size_employees inside notebook copy only per Q28. — `IQR fences: [0.00, 1177.62] \| Capped rows: 306 Max before: 16408.69 -> Max after: 1177.62` |
| Q29 | 29 | **PASS** | PNG |  |
| Q30 | 30 | **PASS** | Text | Used verified delimiter-aware parser; 313 ambiguous rows kept NaT prior to Q31. — `Date parse breakdown: iso_dash 3850 named_month 427 iso_slash 421 verified_dmy 260 verified_mdy 229 ambiguous_dash 163 a` |
| Q31 | 31 | **PASS** | Text | Filled 313 ambiguous dates with verified median per Q31 (caveat documented). — `Median fallback date: 2024-05-18 \| Reference max date: 2025-09-26 count 5500.00 mean 496.35 std 277.61 min 0.00 25% 265.` |
| Q32 | 32 | **PASS** | Text | `Dropped 'date_of_deal_creation'. Remaining columns: 25` |
| Q33 | 33 | **PASS** | PNG | `count pct deal_won Lost 3106 56.47 Won 2394 43.53 Class imbalance ratio (Lost:Won): 1.297:1 (mild imbalance)` |
| Q34 | 34 | **PASS** | PNG | `final_deal_revenue skewness: 1.400 (strongly right-skewed & bimodal)` |
| Q35 | 35 | **PASS** | PNG |  |
| Q36 | 36 | **PASS** | PNG |  |
| Q37 | 37 | **PASS** | PNG | `Top correlations with final_deal_revenue: deal_amount_quoted 0.2364 rep_experience_years 0.1223 decision_maker_engagemen` |
| Q38 | 38 | **PASS** | Table |  |
| Q39 | 39 | **PASS** | PNG |  |
| Q40 | 40 | **PASS** | Table | `Highest win-rate industry: BFSI (45.56%)` |
| Q41 | 41 | **PASS** | PNG |  |
| Q42 | 42 | **PASS** | Text | `count 5500.0000 mean 0.3892 std 0.2613 min 0.0000 25% 0.2143 50% 0.3333 75% 0.5000 max 2.6667` |
| Q43 | 43 | **PASS** | Text | `touchpoints_bin Low 1797 Medium 1455 High 1154 Very High 1094` |
| Q44 | 44 | **PASS** | Text | `Tree-based models (Decision Tree, Random Forest) partition features using rank-based axis-aligned threshold splits, so m` |
| Q45 | 45 | **PASS** | Text | `deal_won encoded counts: {0: 3106, 1: 2394}` |
| Q46 | 46 | **PASS** | Text | Dropped both deal_id and sales_rep_id from modeling features. — `Dropped identifier columns: ['deal_id', 'sales_rep_id']` |
| Q47 | 47 | **PASS** | Text | `One-hot encoding columns: ['industry', 'lead_source', 'deal_stage', 'competitor_involved', 'region', 'product_category',` |
| Q48 | 48 | **PASS** | Text | `bool 28 float64 11 int64 5 Name: count, dtype: int64 Non-numeric/bool columns remaining: []` |
| Q49 | 49 | **PASS** | Text | `X_clf shape: (5500, 42) \| y_clf shape: (5500,)` |
| Q50 | 50 | **PASS** | Text | `Train: (4400, 42) (Won=0.4352) \| Test: (1100, 42) (Won=0.4355)` |
| Q51 | 51 | **PASS** | Text | `Scaled shapes: (4400, 42) (1100, 42) Why train-only: fitting on full data leaks test mean/std into training preprocessin` |
| Q52 | 52 | **PASS** | Text | `Logistic Regression: {'Accuracy': 0.63, 'Precision': 0.6029, 'Recall': 0.4405, 'F1': 0.509, 'ROC-AUC': 0.6713}` |
| Q53 | 53 | **PASS** | PNG | `TN, FP, FN, TP = [482, 139, 268, 211] -> higher FN misses winnable deals.` |
| Q54 | 54 | **PASS** | Text | `Top 10 Logistic Regression features (\|coef\|): num_touchpoints 0.4339 decision_maker_engagement_score 0.3602 rep_experien` |
| Q55 | 55 | **PASS** | Text | `Decision Tree (max_depth=6): {'Accuracy': 0.5745, 'Precision': 0.5125, 'Recall': 0.4697, 'F1': 0.4902, 'ROC-AUC': 0.5867` |
| Q56 | 56 | **PASS** | Text | `max_depth=6 -> train=0.6759, test=0.5745, gap=0.1014 max_depth=None -> train=1.0000, test=0.5482, gap=0.4518` |
| Q57 | 57 | **PASS** | Text | `Top 10 Decision Tree Gini importances: decision_maker_engagement_score 0.2014 rep_experience_years 0.1928 proposal_custo` |
| Q58 | 58 | **PASS** | Text | `Random Forest: {'Accuracy': 0.6191, 'Precision': 0.6119, 'Recall': 0.3424, 'F1': 0.4391, 'ROC-AUC': 0.6488}` |
| Q59 | 59 | **PASS** | PNG |  |
| Q60 | 60 | **PASS** | Text | `Random Forest averages predictions across bootstrap-sampled trees (bagging), which reduces variance relative to a single` |
| Q61 | 61 | **PASS** | Text | `KNN (k=5): {'Accuracy': 0.5555, 'Precision': 0.4887, 'Recall': 0.453, 'F1': 0.4702, 'ROC-AUC': 0.5518}` |
| Q62 | 62 | **PASS** | PNG | Exploratory odd-k sweep on X_test per Q62 wording; not used for CV-free model selection. — `Best exploratory test accuracy at k=23 (0.5773) Note: Evaluating k directly on X_test is exploratory; production k selec` |
| Q63 | 63 | **PASS** | Text | `KNN computes Euclidean distances across raw feature coordinates, so large-range features (e.g. deal_amount_quoted in hun` |
| Q64 | 64 | **PASS** | Text | `Naive Bayes: {'Accuracy': 0.6164, 'Precision': 0.5674, 'Recall': 0.501, 'F1': 0.5322, 'ROC-AUC': 0.6474}` |
| Q65 | 65 | **PASS** | Text | `Correlation(num_touchpoints, num_meetings) = 0.0173 Correlation(deal_amount_quoted, final_deal_revenue) = 0.2364 Note: C` |
| Q66 | 66 | **PASS** | Table |  |
| Q67 | 67 | **PASS** | Text | Honestly reports stretch bar unmet and notes missing CRM native probability column. — `Best core classifier (by F1): Naive Bayes Accuracy 0.6164 Precision 0.5674 Recall 0.5010 F1 0.5322 ROC-AUC 0.6474 Meets ` |
| Q68 | 68 | **PASS** | PNG |  |
| Q69 | 69 | **PASS** | Text | All-deals scope (n=5,500) matching brief & Q69; drops both deal_won and final_deal_revenue. — `Regression train: (4400, 42) \| test: (1100, 42)` |
| Q70 | 70 | **PASS** | Text | `Scaled regression shapes: (4400, 42) (1100, 42)` |
| Q71 | 71 | **PASS** | Text | `Linear Regression: {'R2': 0.0649, 'RMSE': 285192.24, 'MAE': 228221.91}` |
| Q72 | 72 | **PASS** | PNG |  |
| Q73 | 73 | **PASS** | PNG | `Clear bimodal / heteroscedastic bands reflect Won vs Lost deals combined in all-deals scope.` |
| Q74 | 74 | **PASS** | Text | `Decision Tree Regressor: {'R2': -0.1184, 'RMSE': 311901.16, 'MAE': 229422.68} Random Forest Regressor: {'R2': 0.1273, 'R` |
| Q75 | 75 | **PASS** | PNG |  |
| Q76 | 76 | **PASS** | Text | `KNN Regressor: {'R2': -0.0948, 'RMSE': 308591.08, 'MAE': 244893.83} Linear Regression: {'R2': 0.0649, 'RMSE': 285192.24,` |
| Q77 | 77 | **PASS** | Table |  |
| Q78 | 78 | **PASS** | Text | Honestly reports all-deals stretch bar unmet (bimodal Won/Lost revenue target). — `Best regressor (all deals): Random Forest Regressor R2 0.1273 RMSE 275519.6200 MAE 221144.2800 Meets stretch bar (R2>=0.` |
| Q79 | 79 | **PASS** | Text | `Best RF Classifier params: {'max_depth': 14, 'n_estimators': 100} Best 5-fold CV F1: 0.4732` |
| Q80 | 80 | **PASS** | Text | `Section 15 RF (300, depth=10): {'Accuracy': 0.6191, 'Precision': 0.6119, 'Recall': 0.3424, 'F1': 0.4391, 'ROC-AUC': 0.64` |
| Q81 | 81 | **PASS** | Text | `Best RF Regressor params: {'max_depth': 10} Best CV R2: 0.1872 Test-set R2: 0.1337` |
| Q82 | 82 | **PASS** | Text | Wrapped StandardScaler + LogisticRegression in Pipeline so CV scaling is fold-safe. — `5-fold CV F1 (Logistic Regression across full X_clf): [0.497 0.5251 0.545 0.5018 0.5259] Mean=0.5190 \| Std=0.0176` |
| Q83 | 83 | **PASS** | Text | `With std=0.0176 relative to mean=0.5190, performance shows moderate variance across folds; report the mean +/- std range` |
| Q84 | 84 | **PASS** | Text | `Executive Summary: On the cleaned notebook dataset (n=5500), our best core classifier (Naive Bayes) achieved Accuracy=0.` |
| Q85 | 85 | **PASS** | Text | `Key Production Risks: (1) Features such as 'deal_stage' (including 'Closed'), 'sales_cycle_days', and 'customer_satisfac` |
| Q86 | 86 | **PASS** | Text | Saved demo artifacts to outputs/metrics/nb_q86_*.joblib; frozen models/ untouched. — `Saved & verified notebook demo artifacts (frozen models/ directory untouched): ..\outputs\metrics\nb_q86_best_clf.joblib` |
| Q87 | 87 | **PASS** | Text | `Default LR : {'Accuracy': 0.63, 'Precision': 0.6029, 'Recall': 0.4405, 'F1': 0.509, 'ROC-AUC': 0.6713} Balanced LR: {'Ac` |
| Q88 | 88 | **PASS** | PNG | `Why PR > ROC on imbalance: PR focuses directly on positive-class precision & recall without being inflated by a large tr` |
| Q89 | 89 | **PASS** | Table | Exploratory threshold sweep on X_test per Q89; NOT validation-selected threshold. — `Caveat: This sweep is computed on X_test for exploratory Q89 analysis. For production, select the operating threshold on` |
| Q90 | 90 | **PASS** | Text | `Top 5 Gini (Q59) : ['decision_maker_engagement_score', 'rep_experience_years', 'sales_cycle_days', 'proposal_customizati` |
| Q91 | 91 | **PASS** | PNG |  |
| Q92 | 92 | **PASS** | PNG | `Final CV F1 mean=0.5880 vs Train=0.6032` |
| Q93 | 93 | **PASS** | Text | `Train-CV F1 gap at max size: 0.0152 If train and CV curves converge tightly at a modest score, richer features / better ` |
| Q94 | 94 | **PASS** | PNG |  |
| Q95 | 95 | **PASS** | Text | Documented that decision_maker_engagement_score is continuous (0-10), not binary. — `Schema note: 'decision_maker_engagement_score' is continuous (0-10, nunique = 101 ), NOT a binary flag. Correlation with` |
| Q96 | 96 | **PASS** | Text | `Numeric feature skewness (\|skew\| > 1 = log/Box-Cox candidate): deal_amount_quoted 8.834 sales_cycle_days 2.051 account_t` |
| Q97 | 97 | **PASS** | PNG | `Most skewed feature: 'deal_amount_quoted' \| skew before=8.834 -> after log1p=-2.048` |
| Q98 | 98 | **PASS** | Text | `3-seed test F1 (LR Balanced): {'seed_1': 0.597, 'seed_2': 0.56, 'seed_3': 0.5601} Range: [0.5600, 0.5970] (spread=0.0370` |
| Q99 | 99 | **PASS** | Text | `Stress-test profile predicted class: Lost (P(Won) = 0.0369)` |
| Q100 | 100 | **PASS** | Text | `Voting Ensemble (LR+RF+NB): {'Accuracy': 0.6273, 'Precision': 0.5956, 'Recall': 0.4489, 'F1': 0.5119, 'ROC-AUC': 0.6623}` |
| Q101 | 101 | **PASS** | Text | `Biggest lesson: Unvalidated CRM consolidation introduced mixed currency labels ('$' and 'INR'), ambiguous date formats (` |
| Q102 | 102 | **PASS** | Table | Confirmed all 6 required algorithm families trained inside the notebook. — `CONFIRMED: All 6 required algorithm families trained inside this notebook.` |

## Limitations & Honest Disclaimers

1. **Missing companion file:** `sales_ML_Project_SOLUTIONS.ipynb` referenced in the brief is not present in the workspace or source archive.
2. **Missing CRM native score:** No CRM probability-to-close column exists in `sales_deals_revenue.csv`, so beating the CRM baseline is not claimed in `Q67` or anywhere else.
3. **Notebook vs. production frozen models:** The notebook follows Q25–Q31 sequentially on an in-memory copy of the raw CSV (including median imputation and `company_size_employees` IQR capping), whereas the **frozen production models in `models/`** use the strict leakage-free `src/preprocessing.py` pipelines (`NaN` retained in `sales_deals_cleaned.csv`, train-only imputation, no capping, post-outcome-risk columns excluded). Do not mix notebook-copy metrics with frozen `models/` metrics without labeling which pipeline produced them.
4. **Frozen integrity confirmed:** SHA-256 verification confirmed all **18/18** frozen files (`15` `.joblib` models in `models/`, `data/raw/sales_deals_revenue.csv`, `data/processed/sales_deals_cleaned.csv`, and `notebooks/sales_ML_Project_QUESTIONS.ipynb`) are byte-for-byte unchanged.