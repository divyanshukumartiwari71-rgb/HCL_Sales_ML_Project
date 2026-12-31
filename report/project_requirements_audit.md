# HCL Sales Intelligence & Revenue Forecasting — Project Requirements & Data Audit

**Audit Status:** Read-only pre-modeling audit completed  
**Project Location:** `D:\HCL_Sales_ML_Project`  
**Original Files Audited (Unmodified):**
1. `report/sales_Project_Brief.docx` (14,212 bytes; SHA-256 `D1A012FD10237491F0A904DF0DC3710F8A993D1AD78E736060D16DF016CE3D15`)
2. `notebooks/sales_ML_Project_QUESTIONS.ipynb` (87,171 bytes; 238 cells, 33 sections, 102 questions, 0 outputs, 0 solution code)
3. `data/raw/sales_deals_revenue.csv` (814,146 bytes; 5,566 rows × 25 columns raw; 5,500 rows × 25 columns after exact deduplication)

> **Scope Note:** No original files were modified, no processed datasets were created, no models were trained, and no model metrics or missing requirements were invented. Descriptive statistics below are computed directly from `data/raw/sales_deals_revenue.csv` using read-only inspection.

---

## 1. Project Overview & Objectives (from `sales_Project_Brief.docx`)

### 1.1 Business Setting & Problem Statement
- **Title:** *Machine Learning Capstone Project — Sales — Deal Win/Loss Prediction & Final Revenue Forecasting* (III Year Engineering — Advanced ML Practicum)
- **Organization Context:** B2B enterprise software vendor's Revenue Operations (RevOps) team selling Software, Hardware, Services, and Subscription products globally.
- **Core Pain Points:**
  1. Pipeline forecast accuracy has degraded sharply for deals sourced through **Partner** and **Event** channels, even though the CRM's native probability-to-close score (calibrated primarily on **Inbound** and **Outbound** deals) still reports stable confidence intervals.
  2. The VP of Sales suspects an unmodeled interaction between **competitor involvement**, **proposal customization depth**, and **decision-maker engagement** that differs by **lead source** and **industry vertical**.
  3. Finance separately needs a revenue forecast that replaces the flat win-rate heuristic (`quoted deal amount × flat win-rate`), because realized revenue is materially discounted on competitive deals and the flat-rate approach has caused **two consecutive quarters of guidance misses**.
- **Two-Target Build Requirement:**
  - **Classification:** Binary classifier predicting `deal_won` (Won vs Lost) that beats the CRM's native probability-to-close score — with particular attention to Partner/Event-sourced deals.
  - **Regression:** Continuous regressor predicting `final_deal_revenue` to replace the flat win-rate forecasting heuristic.

### 1.2 Eight Ordered Project Objectives (Brief Section 3)
1. **OBJ-1 — Data Quality Audit:** Audit the raw dataset end-to-end and produce a documented data-quality log covering every anomaly type present (missingness, text-formatted numerics, multi-format dates, categorical inconsistencies, impossible values, duplicates).
2. **OBJ-2 — Cleaning & Reconciliation:** Clean and reconcile the dataset into a fully numeric, model-ready feature matrix without discarding more data than necessary and without introducing target leakage.
3. **OBJ-3 — Feature Engineering:** Engineer at least one derived feature (ratio, interaction, or binned feature) beyond the raw columns provided.
4. **OBJ-4 — Six Required Algorithms:** Train and rigorously evaluate all six required algorithms — Logistic Regression, Linear Regression, Decision Tree, Random Forest, KNN, and Naive Bayes — split correctly across the classification and regression targets.
5. **OBJ-5 — Consolidated Model Comparisons:** Compare all classification models on Accuracy, Precision, Recall, F1, and ROC-AUC, and all regression models on R², RMSE, and MAE, in a single consolidated table for each.
6. **OBJ-6 — Class Imbalance Handling:** Diagnose and address class imbalance in the classification target using at least one concrete technique (class weighting, threshold tuning) rather than reporting accuracy alone.
7. **OBJ-7 — Hyperparameter Tuning:** Tune the best-performing model's hyperparameters via cross-validated grid search and quantify the improvement over default settings.
8. **OBJ-8 — Business Recommendation:** Translate the strongest model's feature importances into a plain-language business recommendation that names concrete, actionable levers.

### 1.3 Eight Required Methodology Phases (Brief Section 4)
1. **Phase 1 — Data Understanding & Quality Audit:** Profile shape, dtypes, summary statistics, numeric ranges vs domain logic; count and categorize anomalies before altering any value.
2. **Phase 2 — Data Cleaning & Reconciliation:** Regex-based parser for text-formatted numerics, explicit mapping for categorical spelling/casing, mixed-format date parsing, statistically justified imputation (median for skewed numerics, mode for categoricals), removal/capping of physically impossible and extreme outlier values.
3. **Phase 3 — Exploratory Data Analysis:** Target distributions (including classification imbalance ratio), univariate distributions, bivariate/multivariate relationships (correlation heatmaps, grouped comparisons, cross-tabulations).
4. **Phase 4 — Feature Engineering & Encoding:** Construct at least one derived feature, remove identifier columns, one-hot encode categoricals, confirm every remaining column is numeric.
5. **Phase 5 — Model Building (Classification Target):** Stratified split, feature scaling for distance/probability-based models, train Logistic Regression, Decision Tree, Random Forest, KNN, and Naive Bayes; evaluate all five on the same held-out test set across all five metrics.
6. **Phase 6 — Model Building (Regression Target):** Unstratified split (continuous target), scaling as needed, train Linear Regression, Decision Tree Regressor, Random Forest Regressor, and KNN Regressor; evaluate on R², RMSE, and MAE on the same held-out test set.
7. **Phase 7 — Tuning, Imbalance Handling & Interpretation:** Class weighting and/or threshold tuning, cross-validated grid search on best classifier and regressor, impurity-based and permutation-based feature importances.
8. **Phase 8 — Business Recommendation & Deployment Considerations:** Final comparison tables, plain statement on whether the target performance bar was met, production model recommendation for each task, and at least one deployment risk (e.g., inference-time feature availability, fairness, data drift).

---

## 2. Expected Deliverables & Report Format

### 2.1 Explicit Deliverables (Brief Section 7 & Notebook Cell 0)
1. A reconciled, deduplicated opportunity-level dataset ready for RevOps consumption.
2. A win/loss classifier (`deal_won`) that improves on the CRM's native probability-to-close score, especially for Partner/Event deals.
3. A revenue regressor (`final_deal_revenue`) replacing the flat win-rate forecasting heuristic.
4. A comparative evaluation across Logistic Regression, Decision Tree, Random Forest, KNN, and Naive Bayes *(note: Linear Regression is required in Brief metadata, Sections 3 & 6, Notebook header, Q71, Q77, and Q102; see Ambiguity A-3 below)*.
5. A sales-process narrative identifying which rep behaviours most influence win rate.
6. Honest **gap analysis** if the best model does not fully reach the stretch target performance bar after imbalance-handling and hyperparameter tuning.
7. Saved best classifier and regressor artifacts serialized via `joblib` (Q86).

### 2.2 Required Report / Documentation Format
- **Explicit file format specified in brief or notebook:** **None.** Neither `sales_Project_Brief.docx` nor `sales_ML_Project_QUESTIONS.ipynb` prescribes a final report file type (PDF, DOCX, PPTX, etc.), page limit, citation style, or grading rubric.
- **Required written/narrative components inside the notebook (and transferable to a final report):**
  - Data-quality audit summary table/markdown (Q17)
  - Imputation justification based on skewness (Q24)
  - Outlier handling justification (Q27)
  - Conceptual justifications: `deep=True` memory (Q4), unique IDs (Q9), tree vs scaling sensitivity (Q44, Q63), train-only scaler fit (Q51), Random Forest generalization (Q60), Naive Bayes independence violation (Q65), PR curve vs ROC under imbalance (Q88), CV stability (Q83), learning-curve data vs feature investment (Q93)
  - Target-bar assessment & production recommendations (Q67, Q78)
  - One-paragraph executive summary for business stakeholders naming recommended classifier, regressor, key metrics, and top 3 drivers for each (Q84)
  - Production deployment risk / limitation (Q85)
  - Biggest data-quality lesson & prevention process (Q101)
  - Algorithm completeness checklist confirming all 6 required families (Q102)
- **Additional companion files referenced in Brief Section 8:**
  - `sales_deals_revenue.csv` — present in `data/raw/`
  - `sales_ML_Project_QUESTIONS.ipynb` — present in `notebooks/`
  - `sales_ML_Project_SOLUTIONS.ipynb` — **not present** (see Ambiguity A-1)

---

## 3. Classification, Regression, Evaluation & Business Requirements

### 3.1 Required Algorithms & Task Mapping (Brief Section 6 & Notebook Sections 13–24, 32)

| Algorithm Family | Classification (`deal_won`) | Regression (`final_deal_revenue`) | Scaling Required? | Key Notebook Requirements |
| --- | --- | --- | --- | --- |
| **Logistic Regression** | Yes (`LogisticRegression`) | No | Yes (`StandardScaler`) | `max_iter=1000` (Q52), confusion matrix (Q53), top-10 coefs (Q54), `class_weight='balanced'` (Q87) |
| **Linear Regression** | No | Yes (`LinearRegression`) | Yes (`StandardScaler`) | Baseline regressor (Q71), predicted vs actual (Q72), residual plot (Q73) |
| **Decision Tree** | Yes (`DecisionTreeClassifier`) | Yes (`DecisionTreeRegressor`) | No | Clf: `max_depth=6` & `None` overfitting check, top-10 Gini (Q55–Q57); Reg: `max_depth=8` (Q74) |
| **Random Forest** | Yes (`RandomForestClassifier`) | Yes (`RandomForestRegressor`) | No | Clf: `n_estimators=300, max_depth=10`, top-15 importances (Q58–Q59), 5-fold `GridSearchCV` (Q79–Q80); Reg: `n_estimators=300, max_depth=12`, top-10 importances (Q74–Q75), `GridSearchCV` (Q81) |
| **K-Nearest Neighbours** | Yes (`KNeighborsClassifier`) | Yes (`KNeighborsRegressor`) | Yes (`StandardScaler`) | Clf: `n_neighbors=5`, odd-k sweep `1..25` (Q61–Q62); Reg: `n_neighbors=7` (Q76) |
| **Naive Bayes** | Yes (`GaussianNB`) | No | Yes (`StandardScaler`) | Fitted on scaled data, independence-violation discussion (Q64–Q65) |
| **Soft Voting Ensemble** | Yes (`VotingClassifier`) | No | Per member estimator | LR + RF + NB, `voting='soft'`, compared to single best (Q100) |

### 3.2 Target Variables & Leakage Prevention
- **Classification target:** `deal_won` (`Lost` / `Won`, encoded to binary `0` / `1` in Q45).
  - Must drop `deal_id` (Q46) and `final_deal_revenue` (Q49) from `X_clf`.
  - Stratified 80/20 split with `random_state=42` (Q1, Q50).
- **Regression target:** `final_deal_revenue` (continuous float).
  - Must drop `deal_won` and `final_deal_revenue` from `X_reg` (Q69).
  - Plain 80/20 split (no stratification required; Q69).

### 3.3 Evaluation Metrics & Target Performance Bar

| Task | Required Metrics | Comparison Table Sort | Stretch Target Bar (Brief Section 7) | Additional Diagnostic Evaluations |
| --- | --- | --- | --- | --- |
| **Classification (`deal_won`)** | Accuracy, Precision, Recall, F1, ROC-AUC | Consolidated table of 5 classifiers sorted by **F1 descending** (Q66) | **Accuracy ≥ 80%**, **ROC-AUC ≥ 0.76**, **F1 ≥ 0.75** | Confusion matrix (Q53), ROC curves overlay (Q68), 5-fold CV F1 mean/std across full dataset (Q82–Q83), PR curve (Q88), threshold sweep `0.1–0.9` (Q89), permutation importance (Q90), PDP (Q91), learning curve (Q92), 3-seed stability check (Q98), synthetic stress-test row (Q99) |
| **Regression (`final_deal_revenue`)** | R², RMSE, MAE | Consolidated table of 4 regressors sorted by **R² descending** (Q77) | **R² ≥ 0.65**, **RMSE ≤ 60,000** (currency units) | Predicted vs actual 45° plot (Q72), residuals vs predicted plot for heteroscedasticity (Q73), RF feature importances (Q75) |

### 3.4 Business-Specific Requirements (Partner, Event & Finance Focus)
From the Brief (Sections 1, 2.1, 2.3, 2.4, 7) and Notebook Cell 0:
1. **Partner & Event Channel Accuracy:** The classifier must specifically improve prediction quality on **Partner** and **Event** sourced deals, where the CRM's native probability-to-close score is stated to be unreliable. Evaluating overall accuracy alone without checking Partner/Event performance fails to address RevOps' stated pain point.
2. **Interaction Hypothesis:** The VP of Sales specifically suspects an unmodeled interaction among **`competitor_involved`**, **`proposal_customization_score`**, and **`decision_maker_engagement_score`** that varies by **`lead_source`** and **`industry`**.
3. **Competitive Discounting & Revenue Guidance:** Finance requires replacing the flat win-rate heuristic (`quoted × flat win-rate`) with a deal-level `final_deal_revenue` regressor that accounts for realized discounting on competitive deals.
4. **Actionable Rep-Behaviour Narrative:** Identify which rep behaviours most influence win rate and translate top feature importances into plain-language levers.
5. **Descriptive Baseline Snapshot of `lead_source` (Deduplicated `n = 5,500`, typos mapped to canonical labels; NO modeling):**

| `lead_source` (canonical) | Deal Count | Won Count | Win Rate | Mean `final_deal_revenue` |
| --- | ---: | ---: | ---: | ---: |
| Event | 1,097 | 472 | 43.03% | 193,954.23 |
| Inbound | 1,136 | 502 | 44.19% | 208,624.08 |
| Outbound *(incl. `Outboud`)* | 1,084 | 460 | 42.44% | 200,220.65 |
| Partner | 1,050 | 443 | 42.19% | 194,206.66 |
| Referral *(incl. `Referal`)* | 1,133 | 517 | 45.63% | 214,030.65 |

*Observation only:* In the raw dataset, `Partner` (42.19%, mean 194,206.66) and `Event` (43.03%, mean 193,954.23) have the two lowest mean realized revenues; `Partner` also has the lowest win rate, slightly below `Outbound` (42.44%).

---

## 4. Dataset Audit (`data/raw/sales_deals_revenue.csv`)

### 4.1 High-Level Summary
- **Raw shape:** **5,566 rows × 25 columns** (every row has 25 fields; all column names are already lower_snake_case with no leading/trailing whitespace).
- **Exact duplicate rows:** **66 excess duplicate rows (1.19%)** (66 duplicate groups involving 132 raw rows). Matches brief's "~1.2% fully duplicated rows."
- **Deduplicated shape:** **5,500 rows × 25 columns**.
- **Primary key uniqueness after deduplication:** `deal_id` has **5,500 unique values / 5,500 rows** (100% unique).
- **`sales_rep_id` cardinality:** **119 unique IDs** (`1001`–`1119`).
- **Classification target balance (`deal_won`):**
  - Raw (`n = 5,566`): `Lost` = 3,149 (56.58%), `Won` = 2,417 (43.42%), ratio = **1.30:1**.
  - Deduplicated (`n = 5,500`): `Lost` = 3,106 (56.47%), `Won` = 2,394 (43.53%), ratio = **1.30:1**.

### 4.2 Column-by-Column Schema, Missing Values & Anomalies (Raw `n = 5,566`, with Deduped Missing Count Noted)

| # | Column Name | Inferred Raw Type | Expected Type | Missing Raw (n / %) | Missing Dedup (n / %) | Unique Raw (Norm) | Key Observed Range / Values & Anomalies |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| 1 | `deal_id` | string/object | identifier (drop) | 0 (0.00%) | 0 (0.00%) | 5,500 (5,500) | Unique after exact dedup (`DEAL500428`, etc.) |
| 2 | `sales_rep_id` | int | identifier / categorical | 0 (0.00%) | 0 (0.00%) | 119 (119) | `1001`–`1119`; stored as int, no missing |
| 3 | `industry` | string/object | categorical | 392 (7.04%) | 389 (7.07%) | 23 (6) | 6 canonical values (`BFSI`, `Education`, `Healthcare`, `Manufacturing`, `Retail`, `Technology`); **981 deduped non-canonical rows** (casing + 335 with stray spaces) |
| 4 | `company_size_employees` | float | numeric (int-like) | 243 (4.37%) | 241 (4.38%) | 1,307 | Raw min `-827.12`, max `16,408.69`, med `278.00`; **15 negative**, **52 fractional**, 276 IQR outliers (raw) |
| 5 | `lead_source` | string/object | categorical | 0 (0.00%) | 0 (0.00%) | 7 (7) | 5 canonical + 2 typos: `Outboud` (91 raw) and `Referal` (83 raw); **171 deduped typo rows** |
| 6 | `deal_stage` | string/object | categorical | 0 (0.00%) | 0 (0.00%) | 5 (5) | `Qualification` (1,161), `Negotiation` (1,114), `Closed` (1,113), `Proposal` (1,093), `Prospecting` (1,085) — raw counts |
| 7 | `deal_amount_quoted` | mixed numeric/text | float | 468 (8.41%) | 459 (8.35%) | 4,663 | 4,326 bare floats + **772 raw / 763 deduped currency-text strings** (`$` = 388 raw / 382 dedup; `INR` = 384 raw / 381 dedup); **24 negative** after parsing; max `9,986,766.31` |
| 8 | `num_touchpoints` | int | int | 0 (0.00%) | 0 (0.00%) | 22 | `0`–`21`, med `9`, mean `8.97`; 1 zero, 24 IQR outliers (raw) |
| 9 | `num_meetings` | int | int | 0 (0.00%) | 0 (0.00%) | 12 | `0`–`11`, med `3`, mean `3.51`; 177 zeros, 21 IQR outliers (raw) |
| 10 | `num_emails_exchanged` | int | int | 0 (0.00%) | 0 (0.00%) | 28 | `2`–`29`, med `14`, mean `13.91`; 53 IQR outliers (raw) |
| 11 | `discount_offered_percent` | float | float (%) | 0 (0.00%) | 0 (0.00%) | 268 | `0.0`–`31.0`, med `9.2`, mean `9.34`; 352 zeros, 23 IQR outliers (raw) |
| 12 | `sales_cycle_days` | float | numeric (int-like) | 369 (6.63%) | 364 (6.62%) | 276 | Raw min `-311.32`, max `400.00`, med `32.00`; **22 negative**, **41 fractional**, 266 IQR outliers (raw) |
| 13 | `competitor_involved` | string/object | binary categorical | 0 (0.00%) | 0 (0.00%) | 8 (2) | Canonical `Yes`/`No`; **825 deduped non-canonical rows** (casing + 268 raw stray spaces) |
| 14 | `region` | string/object | categorical | 0 (0.00%) | 0 (0.00%) | 5 (5) | `North America`, `LATAM`, `APAC`, `Europe`, `MEA` (clean) |
| 15 | `product_category` | string/object | categorical | 0 (0.00%) | 0 (0.00%) | 4 (4) | `Subscription`, `Hardware`, `Services`, `Software` (clean) |
| 16 | `renewal_flag` | string/object | binary categorical | 0 (0.00%) | 0 (0.00%) | 2 (2) | `No` (3,915), `Yes` (1,651) raw (clean) |
| 17 | `account_tenure_years` | float | float | 0 (0.00%) | 0 (0.00%) | 173 | `0.0`–`20.0`, med `2.1`, mean `3.08`; 76 zeros, 269 IQR outliers (raw) |
| 18 | `customer_satisfaction_score` | float | float (score) | 398 (7.15%) | 393 (7.15%) | 81 | `1.6`–`10.0`, med `7.2`, mean `7.15`; 17 IQR outliers (raw) |
| 19 | `quarter` | string/object | categorical | 0 (0.00%) | 0 (0.00%) | 4 (4) | `Q1`–`Q4`, roughly balanced (1,375–1,411 raw) |
| 20 | `rep_experience_years` | float | float | 0 (0.00%) | 0 (0.00%) | 209 | `0.0`–`25.0`, med `2.7`, mean `3.93`; 59 zeros, 273 IQR outliers (raw) |
| 21 | `proposal_customization_score` | float | float (score) | 0 (0.00%) | 0 (0.00%) | 98 | `0.0`–`10.0`, med `6.4`, mean `6.41`; 5 zeros, 19 IQR outliers (raw) |
| 22 | `decision_maker_engagement_score` | float | float (score) | 220 (3.95%) | 217 (3.95%) | 101 | `0.0`–`10.0`, med `6.0`, mean `6.00`; 13 zeros, 0 IQR outliers (raw) |
| 23 | `date_of_deal_creation` | string/object | datetime | 0 (0.00%) | 0 (0.00%) | 2,337 | Mixed formats: `YYYY-MM-DD` (3,899 raw), `DD-MM-YYYY` (428), `YYYY/MM/DD` (427), `MM/DD/YYYY` (382), `DD Mon YYYY` (430); **1,650 deduped non-ISO rows** |
| 24 | `final_deal_revenue` | float | float (**regression target**) | 0 (0.00%) | 0 (0.00%) | 3,889 | `0.00`–`1,460,071.65`, med `14,584.81`, mean `202,130.55`; 1,627 zeros (raw); 151 IQR outliers (raw) |
| 25 | `deal_won` | string/object | binary (**classification target**) | 0 (0.00%) | 0 (0.00%) | 2 (2) | `Lost` (3,149 raw / 3,106 dedup), `Won` (2,417 raw / 2,394 dedup) |

*Sentinel/whitespace note:* Beyond the empty strings and stray spaces in `industry` and `competitor_involved`, no literal `"NA"`, `"N/A"`, `"null"`, `"None"`, `"Unknown"`, `"-"`, or `"?"` sentinel strings were detected.

### 4.3 Deep-Dive Anomaly Checks
1. **Currency-text scale check (`deal_amount_quoted`, raw):**
   - `BARE_NUM` (`n = 4,326`): min `-1,949,168.83`, median `502,424.25`, max `9,986,766.31`, 19 negative; Won `final_deal_revenue / deal_amount_quoted` median = **0.901**.
   - `USD_$` (`n = 388`): min `-844,911.27`, median `517,866.17`, max `7,941,272.90`, 1 negative; Won ratio median = **0.909**.
   - `INR` (`n = 384`): min `-1,809,899.00`, median `520,944.00`, max `7,845,824.00`, 4 negative; Won ratio median = **0.911**.
   - Regex stripping (`[^0-9.\-]`) produced **0 parse failures** across all non-empty rows.
2. **Date format ambiguity (`date_of_deal_creation`, deduped `n = 5,500`):**
   - `DD-MM-YYYY`: 260 rows have first field > 12 (DMY) and 0 have second > 12, confirming DMY convention — **163 rows have both ≤ 12**.
   - `MM/DD/YYYY`: 229 rows have second field > 12 (MDY) and 0 have first > 12, confirming MDY convention — **150 rows have both ≤ 12**.
3. **Target consistency (`final_deal_revenue` vs `deal_won`):**
   - **1,570 / 3,106** deduped `Lost` deals have `final_deal_revenue > 0` (raw range `0.00`–`53,149.39`, raw mean `6,010.41`).
   - **75 / 2,394** deduped `Won` deals have `final_deal_revenue == 0`.
4. **`deal_stage` distribution vs `deal_won` (deduped):**
   - `Closed`: 1,100 (43.45% Won), `Negotiation`: 1,100 (44.55% Won), `Proposal`: 1,078 (44.06% Won), `Prospecting`: 1,072 (42.63% Won), `Qualification`: 1,150 (42.96% Won).

---

## 5. Complete List of All 102 Notebook Questions (Original Order)

Verified: **102 contiguous questions (`Q1`–`Q102`)** across **33 sections (`Section 0`–`Section 32`)**.

### Section 0 — Environment Setup
- **Q1.** Import every library you will need for this project (pandas, numpy, matplotlib, seaborn, and the relevant scikit-learn modules for preprocessing, model_selection, the five algorithm families, and metrics). Set a random seed of 42 wherever a function accepts one.

### Section 1 — Data Loading & Initial Inspection
- **Q2.** Load `sales_deals_revenue.csv` into a DataFrame called `df`. Report its shape (rows, columns).
- **Q3.** Standardize all column names to lower_snake_case and strip any leading/trailing whitespace from column names themselves (not just their values).
- **Q4.** Print the memory usage of the DataFrame in megabytes using `df.memory_usage(deep=True)`. Why does `deep=True` matter for a DataFrame containing many object/string columns?
- **Q5.** Print the data types of every column. Identify which columns you would *expect* to be numeric but are actually stored as `object`.
- **Q6.** Display summary statistics (`describe()`) for numeric columns and separately for categorical columns. Do any numeric ranges violate domain logic (e.g. `sales_cycle_days` cannot be negative and `deal_amount_quoted` cannot be negative)?
- **Q7.** Check for fully duplicated rows in `df`. How many are there, and what fraction of the dataset do they represent?
- **Q8.** Drop the duplicate rows identified above and reset the index. Confirm the new shape of `df`.
- **Q9.** Check whether the identifier column `deal_id` is unique per row after deduplication. What would it mean if it were not?

### Section 2 — Data Quality & Anomaly Audit
- **Q10.** Compute the count and percentage of missing values for every column. Which columns exceed 5% missingness?
- **Q11.** Inspect unique values of every categorical column. Identify columns where the same category appears multiple times with different casing or stray whitespace (e.g. within `industry`).
- **Q12.** Focusing on `lead_source`, list every distinct spelling variant present. How many rows does each typo variant affect?
- **Q13.** Column `deal_amount_quoted` is supposed to be purely numeric, yet some values are formatted as text strings (e.g. currency symbols, unit suffixes, thousands separators). Isolate and display 15 example rows where this column is not a clean numeric type.
- **Q14.** Column `date_of_deal_creation` contains dates written in multiple formats (e.g. DD-MM-YYYY, MM/DD/YYYY, YYYY/MM/DD). Demonstrate with 10 examples why a naive `pd.to_datetime()` call without format hints is unreliable here.
- **Q15.** For every numeric column intended for modelling, compute the interquartile range (IQR) and flag rows that lie beyond 1.5×IQR from Q1/Q3. Which columns have the highest proportion of statistical outliers?
- **Q16.** Specifically examine `sales_cycle_days` and `company_size_employees`. Are any values physically impossible given domain logic (`sales_cycle_days` cannot be negative and `deal_amount_quoted` cannot be negative)? Count and display them.
- **Q17.** Summarize your full data-quality audit in a short markdown cell: list every anomaly type you found (missingness, currency-as-text, multi-format dates, casing inconsistencies, typos, impossible values, duplicates) with an approximate affected-row count for each.

### Section 3 — Cleaning Numeric-as-Text Columns
- **Q18.** Write a cleaning function that strips currency symbols, unit suffixes, commas, and stray whitespace from `deal_amount_quoted` and casts the result to `float`. Store the result in a new column `deal_amount_quoted_clean`.
- **Q19.** Verify your cleaning worked: compare `df['deal_amount_quoted_clean'].isna().sum()` against the original missing count in `deal_amount_quoted`. They should match (cleaning should not introduce *new* missingness beyond what already existed).
- **Q20.** Drop the original messy `deal_amount_quoted` column and rename `deal_amount_quoted_clean` back to `deal_amount_quoted`.

### Section 4 — Standardizing Categorical Text
- **Q21.** Write a function to standardize categorical text: strip leading/trailing whitespace and convert to a consistent title case. Apply it to `industry` and `competitor_involved`.
- **Q22.** Build an explicit mapping dictionary to fix the spelling variants you found in `lead_source` (e.g. `{'Referal': 'Referral', 'Outboud': 'Outbound'}`), then apply it with `.replace()`.
- **Q23.** After cleaning, re-print `.unique()` for every categorical column to confirm no near-duplicate categories remain.

### Section 5 — Missing Value Treatment
- **Q24.** For each numeric column with missing values, decide and justify (in a markdown comment) whether median or mean imputation is more appropriate given the column's skewness.
- **Q25.** Impute all numeric missing values using `SimpleImputer` with the strategy you justified above. Impute categorical missing values with the most frequent category.
- **Q26.** Confirm there are zero missing values left anywhere in `df`.

### Section 6 — Outlier Detection & Treatment
- **Q27.** Remove or correct physically impossible values identified earlier (per the rule: `sales_cycle_days` cannot be negative and `deal_amount_quoted` cannot be negative). Decide whether to drop those rows or cap them, and justify your choice.
- **Q28.** For the remaining extreme-but-plausible outliers in `company_size_employees`, apply IQR-based capping (winsorization) at the 1.5×IQR fences rather than deletion.
- **Q29.** Visualize before/after boxplots for one treated column to confirm the outlier treatment worked as intended.

### Section 7 — Date Parsing & Feature Extraction
- **Q30.** Parse `date_of_deal_creation` robustly despite its mixed formats.
- **Q31.** Any dates that failed to parse should be imputed with the median date. Then engineer a numeric feature `days_since_reference` measuring days between `date_of_deal_creation` and the most recent date in the dataset.
- **Q32.** Drop the raw `date_of_deal_creation` column now that you have extracted a usable numeric feature from it.

### Section 8 — Exploratory Data Analysis: Univariate
- **Q33.** Plot the distribution of the classification target `deal_won`. What is the class imbalance ratio?
- **Q34.** Plot a histogram with KDE overlay for the regression target `final_deal_revenue`. Is it approximately normally distributed, or skewed?
- **Q35.** Plot histograms for the three numeric features `company_size_employees`, `num_touchpoints`, and `num_meetings` in a single figure with subplots.
- **Q36.** Produce bar charts of value counts for the categorical features `industry` and `lead_source`.

### Section 9 — Exploratory Data Analysis: Bivariate & Multivariate
- **Q37.** Compute the correlation matrix of all numeric features and plot it as a heatmap. Which features are most strongly correlated with `final_deal_revenue`?
- **Q38.** Group the data by `deal_won` and compare the mean of `company_size_employees` and `num_emails_exchanged` between classes. Are the differences intuitive given the business context?
- **Q39.** Create boxplots of `num_touchpoints` split by `deal_won` to visualize how the distribution differs between classes.
- **Q40.** Cross-tabulate `industry` against `deal_won` and compute the response/event rate per category. Which category has the highest rate?
- **Q41.** Create a scatterplot of `company_size_employees` vs `final_deal_revenue`, colored by `deal_won`. What relationship, if any, do you observe?

### Section 10 — Feature Engineering
- **Q42.** Engineer at least one new ratio or interaction feature from existing numeric columns that you believe captures signal not present in any single raw column (e.g. a ratio between two related quantities).
- **Q43.** Bin `num_touchpoints` into 4 quantile-based categories (e.g. Low/Medium/High/Very High) using `pd.qcut`.
- **Q44.** Justify in one or two sentences why tree-based models (Decision Tree, Random Forest) are less sensitive to the exact binning/scaling choices you just made than Logistic Regression, KNN, or Naive Bayes are.

### Section 11 — Encoding Categorical Variables
- **Q45.** Encode the binary/ordinal target `deal_won` into a numeric 0/1 column if it is not already numeric.
- **Q46.** Drop the identifier column `deal_id` since it carries no predictive signal and, being high-cardinality text, would otherwise be shredded into thousands of useless dummy columns by one-hot encoding.
- **Q47.** One-hot encode all remaining nominal categorical feature columns, dropping the first level of each to avoid the dummy-variable trap.
- **Q48.** Confirm that every remaining column in `df` is now numeric (int, float, or bool).

### Section 12 — Train/Test Split for Classification Target `deal_won`
- **Q49.** Separate features (`X_clf`) from the classification target (`y_clf = df['deal_won']`), making sure to also drop `final_deal_revenue` from `X_clf` (it must not leak into the classification task).
- **Q50.** Split into training and test sets (80/20), stratifying on the target to preserve class balance in both splits.
- **Q51.** Fit a `StandardScaler` on the training features only, then transform both train and test sets. Why must the scaler be fit only on the training data?

### Section 13 — Logistic Regression
- **Q52.** Train a `LogisticRegression` model (with `max_iter=1000`) on the scaled training data. Report accuracy, precision, recall, F1-score, and ROC-AUC on the test set.
- **Q53.** Plot the confusion matrix for the Logistic Regression model. Which class does it struggle with more, and does that matter for this business problem?
- **Q54.** Extract and rank the top 10 most influential features by the absolute value of their Logistic Regression coefficients.

### Section 14 — Decision Tree Classifier
- **Q55.** Train a `DecisionTreeClassifier` with `max_depth=6` (to control overfitting) on the *unscaled* training data. Report the same five metrics as for Logistic Regression.
- **Q56.** Compare training accuracy vs test accuracy for this tree. Is there evidence of overfitting? Try `max_depth=None` (unlimited) and observe how the gap changes.
- **Q57.** Print the top 10 features by Gini importance from the depth-limited tree.

### Section 15 — Random Forest Classifier
- **Q58.** Train a `RandomForestClassifier` with 300 trees and `max_depth=10`. Report all five metrics and compare against the single Decision Tree.
- **Q59.** Plot the top 15 feature importances from the Random Forest as a horizontal bar chart.
- **Q60.** Explain in 2–3 sentences why Random Forest typically achieves better generalization than a single Decision Tree, referencing bagging and feature subsampling.

### Section 16 — K-Nearest Neighbours
- **Q61.** Train a `KNeighborsClassifier` with `n_neighbors=5` on the *scaled* training data (KNN is distance-based, so scaling is mandatory here). Report all five metrics.
- **Q62.** Run an elbow-style search over `k = 1, 3, 5, 7, ..., 25` plotting test accuracy against `k`. Which `k` would you select and why?
- **Q63.** Explain why omitting the scaling step in Section 12 would silently degrade KNN's performance far more than it would degrade the Decision Tree or Random Forest.

### Section 17 — Naive Bayes
- **Q64.** Train a `GaussianNB` classifier on the scaled training data. Report all five metrics.
- **Q65.** Naive Bayes assumes conditional independence of features given the class. Identify two features in this dataset that are likely correlated with each other, violating that assumption, and discuss whether this hurt performance in practice based on your results above.

### Section 18 — Classification Model Comparison
- **Q66.** Assemble a single comparison DataFrame with rows = {Logistic Regression, Decision Tree, Random Forest, KNN, Naive Bayes} and columns = {Accuracy, Precision, Recall, F1, ROC-AUC}. Sort by F1-score descending.
- **Q67.** Based on the comparison table, does any model meet the target bar specified in the brief (Accuracy ≥ 80%, ROC-AUC ≥ 0.76, F1 ≥ 0.75)? Which model would you recommend for production and why?
- **Q68.** Plot ROC curves for all five classifiers on the same axes for direct visual comparison.

### Section 19 — Train/Test Split for Regression Target `final_deal_revenue`
- **Q69.** Build `X_reg` / `y_reg` for the regression task, dropping both `deal_won` and `final_deal_revenue` from the feature matrix, then split 80/20 (no stratification needed for a continuous target).
- **Q70.** Scale the regression features with a fresh `StandardScaler` (fit on training data only) — required for Linear Regression and KNN Regressor, harmless for tree-based regressors.

### Section 20 — Linear Regression
- **Q71.** Train a `LinearRegression` model on the scaled training data. Report R², RMSE, and MAE on the test set for `final_deal_revenue`.
- **Q72.** Plot predicted vs. actual values for the test set as a scatterplot with a 45-degree reference line. A well-fitting model clusters tightly around the diagonal.
- **Q73.** Plot the residuals (actual − predicted) against predicted values. Is there any visible pattern (heteroscedasticity) that would violate Linear Regression's assumptions?

### Section 21 — Decision Tree & Random Forest Regressors
- **Q74.** Train a `DecisionTreeRegressor` (`max_depth=8`) and a `RandomForestRegressor` (`n_estimators=300, max_depth=12`) on the *unscaled* regression training data. Report R², RMSE, and MAE for both.
- **Q75.** Plot the top 10 feature importances from the Random Forest Regressor. Do the top drivers make business sense given the problem statement?

### Section 22 — KNN Regressor
- **Q76.** Import and train a `KNeighborsRegressor` (`n_neighbors=7`) on the scaled regression data. Report R², RMSE, MAE, and compare against Linear Regression.

### Section 23 — Regression Model Comparison
- **Q77.** Assemble a comparison table across Linear Regression, Decision Tree Regressor, Random Forest Regressor, and KNN Regressor with columns R², RMSE, MAE, sorted by R² descending.
- **Q78.** Does any regressor meet the target bar from the brief (R² ≥ 0.65, RMSE ≤ 60,000 on revenue in currency units)? Which would you deploy, and what trade-off (interpretability vs. accuracy) does your choice imply?

### Section 24 — Hyperparameter Tuning
- **Q79.** Run a `GridSearchCV` (5-fold, `scoring='f1'`) over at least 3 values each of `n_estimators` and `max_depth` for the Random Forest Classifier. Report the best parameters and best cross-validated F1.
- **Q80.** Evaluate the tuned Random Forest Classifier (`grid.best_estimator_`) on the held-out test set. Did tuning meaningfully improve F1 and ROC-AUC over your Section 15 default-hyperparameter model?
- **Q81.** Run a similarly small `GridSearchCV` over `max_depth` for the Random Forest Regressor, scoring on `r2`. Report the best parameters and resulting test-set R².

### Section 25 — Cross-Validation & Stability Check
- **Q82.** Run 5-fold cross-validation (`scoring='f1'`) for your best classifier across the *entire* feature set (not just the train split) to check how stable its performance is across different data partitions.
- **Q83.** A high standard deviation across folds signals instability. Based on your result above, would you trust this model's single test-set score as a reliable estimate of production performance?

### Section 26 — Business Recommendation & Deployment Considerations
- **Q84.** Write a one-paragraph executive summary (as if presenting to the business stakeholders described in the problem statement) naming your recommended classifier, recommended regressor, their key metrics, and the top 3 features driving each.
- **Q85.** Identify one risk or limitation of deploying your chosen model in production (e.g. data drift, fairness across a demographic group, reliance on features that may not be available at inference time).
- **Q86.** Save your final best classifier and regressor to disk using `joblib` so they can be loaded later without retraining.

### Section 27 — Handling Class Imbalance
- **Q87.** Retrain Logistic Regression with `class_weight='balanced'` instead of the default. Does recall on the minority class (Won) improve, and at what cost to precision?
- **Q88.** Plot a precision-recall curve for your best classifier. Why is precision-recall often more informative than ROC for an imbalanced dataset like this one?
- **Q89.** Sweep the classification decision threshold from 0.1 to 0.9 in steps of 0.1 for your best classifier's predicted probabilities, and report precision/recall at each threshold. Which threshold would you recommend if the business cost of a false negative is much higher than a false positive?

### Section 28 — Deeper Model Interpretability
- **Q90.** Compute permutation importance for your best classifier on the test set and compare the ranking to the built-in Gini/impurity-based feature importances from Section 15. Do the two rankings agree on the top 5 features?
- **Q91.** Produce a partial dependence plot for the single most important numeric feature in your best classifier, showing how predicted probability changes as that feature varies while holding others at their observed distribution.

### Section 29 — Learning Curves & Sample Efficiency
- **Q92.** Plot a learning curve (training set size vs. cross-validated F1) for your best classifier to diagnose whether more training data would likely help, or whether the model has plateaued.
- **Q93.** Based on the learning curve shape, would you recommend the business invest in collecting more labelled data, or would architectural/feature improvements likely yield a better return?

### Section 30 — Extended Multivariate Analysis
- **Q94.** Produce a pairplot of four numeric features (`company_size_employees`, `num_touchpoints`, `num_meetings`, `final_deal_revenue`), coloured by `deal_won`, to visually scan for separable clusters.
- **Q95.** Create a two-way interaction feature by multiplying `num_emails_exchanged` with the binary flag `decision_maker_engagement_score` (or another binary/count column of your choice), and check its correlation with `deal_won` compared to each parent feature alone.
- **Q96.** Compute a skewness table for every numeric feature after all cleaning/engineering steps, and identify which ones might benefit from a log or Box-Cox transform before being fed to Logistic Regression or KNN.
- **Q97.** Apply a `np.log1p()` transform to the single most skewed feature you identified above and re-check its skewness and histogram shape.

### Section 31 — Robustness & Sanity Checks
- **Q98.** Retrain your best classifier using 3 different random seeds for the train/test split and report the range (min-max) of test F1 across the 3 runs. Is your original single-split result representative?
- **Q99.** Create a synthetic 'stress-test' row representing a plausible but extreme customer/applicant profile (e.g. very high risk on every dimension) and confirm your best classifier predicts the expected class with high confidence.

### Section 32 — Voting Ensemble & Final Wrap-Up
- **Q100.** Combine Logistic Regression, Random Forest, and Naive Bayes into a soft `VotingClassifier` and evaluate it on the test set. Does the ensemble beat your single best model from Section 18?
- **Q101.** In two or three sentences, summarize the single biggest data-quality lesson from this project and how you would change your data collection process to prevent it from recurring in the next intake cycle.
- **Q102.** List every algorithm you trained in this notebook (across both classification and regression tasks) in one place, confirming you have used all six required families: Logistic Regression, Linear Regression, Decision Tree, Random Forest, KNN, and Naive Bayes.

---

## 6. Question-to-Requirement Mapping Table

| Notebook Questions | Section(s) | Brief Phase | Brief Objective(s) | Requirement Area / Deliverable |
| --- | --- | --- | --- | --- |
| Q1 | Sec 0 | Setup | OBJ-4 | Environment & reproducibility (`seed=42`) |
| Q2–Q9 | Sec 1 | Phase 1 | OBJ-1 | Data loading, schema/dtypes, memory, initial domain range check, exact deduplication & `deal_id` uniqueness |
| Q10–Q17 | Sec 2 | Phase 1 | OBJ-1 | Missingness audit, casing/whitespace audit, `lead_source` typos, currency-text & date-format inspection, IQR outliers, impossible negatives, full audit summary |
| Q18–Q20 | Sec 3 | Phase 2 | OBJ-2 | Regex cleaning of `deal_amount_quoted` & NaN-preservation check |
| Q21–Q23 | Sec 4 | Phase 2 | OBJ-2 | Categorical text standardization (`industry`, `competitor_involved`, `lead_source` typo map) |
| Q24–Q26 | Sec 5 | Phase 2 | OBJ-2 | Skewness-justified numeric & mode categorical imputation (`SimpleImputer`) |
| Q27–Q29 | Sec 6 | Phase 2 | OBJ-2 | Impossible-value treatment, IQR winsorization (`company_size_employees`), before/after boxplot |
| Q30–Q32 | Sec 7 | Phase 2 / 4 | OBJ-2, OBJ-3 | Mixed-format `date_of_deal_creation` parsing, median fallback, `days_since_reference` extraction |
| Q33–Q36 | Sec 8 | Phase 3 | OBJ-1, OBJ-6 | Univariate EDA on `deal_won` (imbalance ratio), `final_deal_revenue`, numeric & categorical features |
| Q37–Q41 | Sec 9 | Phase 3 | OBJ-1, OBJ-8 | Correlation heatmap, grouped means, touchpoints boxplot, `industry × deal_won`, scatterplot |
| Q42–Q44 | Sec 10 | Phase 4 | OBJ-3 | Ratio/interaction feature, quantile binning of `num_touchpoints`, tree vs linear/distance sensitivity |
| Q45–Q48 | Sec 11 | Phase 4 | OBJ-2 | Binary encoding of `deal_won`, drop `deal_id`, one-hot encoding (`drop_first=True`), numeric check |
| Q49–Q51 | Sec 12 | Phase 5 | OBJ-2, OBJ-4 | `X_clf` leakage removal (drop `final_deal_revenue`), stratified 80/20 split, train-only `StandardScaler` |
| Q52–Q54 | Sec 13 | Phase 5 | OBJ-4, OBJ-5, OBJ-8 | Logistic Regression (5 metrics, confusion matrix, top-10 coefficients) |
| Q55–Q57 | Sec 14 | Phase 5 | OBJ-4, OBJ-5 | Decision Tree Classifier (5 metrics, train/test overfitting check, top-10 Gini) |
| Q58–Q60 | Sec 15 | Phase 5 | OBJ-4, OBJ-5, OBJ-8 | Random Forest Classifier (5 metrics, top-15 importances, bagging explanation) |
| Q61–Q63 | Sec 16 | Phase 5 | OBJ-4, OBJ-5 | KNN Classifier (`k=5`, odd-k sweep `1..25`, scaling rationale) |
| Q64–Q65 | Sec 17 | Phase 5 | OBJ-4, OBJ-5 | GaussianNB Classifier (5 metrics, independence violation analysis) |
| Q66–Q68 | Sec 18 | Phase 5 / 8 | OBJ-5, OBJ-8 | Consolidated 5-model classification comparison table, target-bar check, ROC overlay |
| Q69–Q70 | Sec 19 | Phase 6 | OBJ-2, OBJ-4 | `X_reg` leakage removal (drop `deal_won`, `final_deal_revenue`), 80/20 split, fresh train-only `StandardScaler` |
| Q71–Q73 | Sec 20 | Phase 6 | OBJ-4, OBJ-5 | Linear Regression (R², RMSE, MAE, pred-vs-actual, residual plot) |
| Q74–Q75 | Sec 21 | Phase 6 | OBJ-4, OBJ-5, OBJ-8 | Decision Tree & Random Forest Regressors (R², RMSE, MAE, top-10 importances) |
| Q76 | Sec 22 | Phase 6 | OBJ-4, OBJ-5 | KNN Regressor (`k=7`, R², RMSE, MAE, compare to Linear Regression) |
| Q77–Q78 | Sec 23 | Phase 6 / 8 | OBJ-5, OBJ-8 | Consolidated 4-model regression comparison table, target-bar check, interpretability trade-off |
| Q79–Q81 | Sec 24 | Phase 7 | OBJ-7 | 5-fold `GridSearchCV` for RF Classifier (`f1`) and RF Regressor (`r2`), before/after comparison |
| Q82–Q83 | Sec 25 | Phase 7 | OBJ-4, OBJ-7 | 5-fold CV stability check (mean/std F1 across full `X_clf`) |
| Q84–Q86 | Sec 26 | Phase 8 | OBJ-8 | Executive summary, deployment risk/limitation, `joblib` model persistence |
| Q87–Q89 | Sec 27 | Phase 7 | OBJ-6 | `class_weight='balanced'` Logistic Regression, PR curve, decision-threshold sweep `0.1–0.9` |
| Q90–Q91 | Sec 28 | Phase 7 | OBJ-8 | Permutation importance vs Gini top-5 comparison, partial dependence plot |
| Q92–Q93 | Sec 29 | Phase 7 | OBJ-7, OBJ-8 | Learning curve (sample efficiency) & data vs feature investment recommendation |
| Q94–Q97 | Sec 30 | Phase 3 / 4 | OBJ-3, OBJ-8 | Pairplot, two-way interaction feature, skewness table, `np.log1p()` transform *(placed late — see Ambiguity A-9)* |
| Q98–Q99 | Sec 31 | Phase 7 / 8 | OBJ-4, OBJ-8 | 3-seed split stability check & synthetic stress-test row prediction |
| Q100 | Sec 32 | Phase 7 | OBJ-4 | Soft `VotingClassifier` (LR + RF + NB) vs single best classifier |
| Q101 | Sec 32 | Phase 8 | OBJ-1, OBJ-8 | Biggest data-quality lesson & intake-process prevention |
| Q102 | Sec 32 | Phase 8 | OBJ-4 | Completeness check confirming all 6 required algorithm families |

**Gap Check — Brief Requirements Not Covered by Any Explicit Question in Q1–Q102:**
- Partner & Event channel-stratified classifier evaluation (0 mentions of `partner` or `channel` in Q1–Q102).
- Comparison against the CRM's native probability-to-close score (absent from dataset and 0 mentions of `crm` / `native` in Q1–Q102).
- Comparison against Finance's flat win-rate revenue forecasting heuristic (0 mentions of `flat win` / `flat-rate` in Q1–Q102).
- Explicit interaction check for `competitor_involved × proposal_customization_score × decision_maker_engagement_score` by `lead_source` and `industry` (brief Section 1/2.1).
- Explicit handling of `sales_rep_id` (0 mentions in Q1–Q102; Q46 only names `deal_id`).
- Explicit inspection of 10 other CSV columns in Q1–Q102: `deal_stage`, `discount_offered_percent`, `region`, `product_category`, `renewal_flag`, `account_tenure_years`, `customer_satisfaction_score`, `quarter`, `rep_experience_years`, `proposal_customization_score`.

---

## 7. Ambiguities, Gaps & Discrepancies (Reported Separately)

### Missing Files & Missing Baseline Data
- **A-1 (Missing Companion File):** Brief Section 8 and Notebook Cell 0 reference `sales_ML_Project_SOLUTIONS.ipynb`, which is not in the project folder or the source archive (`All Projects wo solution.zip`).
- **A-2 (Missing CRM Baseline Column):** Both the Brief and Notebook instruct building a classifier that "beats the CRM's native probability-to-close score", yet `sales_deals_revenue.csv` contains **no CRM probability-to-close column**. The only score columns present are `customer_satisfaction_score`, `proposal_customization_score`, and `decision_maker_engagement_score`. A direct quantitative comparison against the CRM native score cannot be computed from this CSV alone without documenting this gap (or defining a transparent proxy baseline, which should be explicitly labeled as a proxy and not the CRM score).

### Requirement & Specification Inconsistencies
- **A-3 (5 vs 6 Algorithms Wording):** Brief Section 7 and Notebook Cell 0 list five algorithms ("Logistic Regression, Decision Tree, Random Forest, KNN and Naive Bayes") under Deliverables, omitting Linear Regression. However, Brief Metadata, Section 3, Section 6, Notebook header, Q71, Q77, and Q102 explicitly require all six including Linear Regression.
- **A-4 (No Report File Format Specified):** Neither the Brief nor the Notebook specifies whether the final report must be DOCX, PDF, Markdown, or PPTX, nor any page/rubric constraints.
- **A-5 (Partner/Event Evaluation Missing from Q1–Q102):** Although Partner and Event channel performance is the centerpiece of the Brief's problem statement, none of the 102 questions asks for a `lead_source`-stratified metric breakdown. Adding supplemental Partner/Event evaluation metrics beyond Q1–Q102 will be necessary to fully satisfy the Brief.

### Dataset Anomalies & Semantic Ambiguities
- **A-6 (`deal_amount_quoted` Currency Mixing — `$` vs `INR`):** 388 raw rows carry `$` and 384 raw rows carry `INR`, while 4,326 are bare floats. No FX rate is provided. Empirically, all three groups share nearly identical medians (~502k–521k) and identical Won `final_deal_revenue / deal_amount_quoted` median ratios (~0.901–0.911), strongly indicating synthetic formatting noise on one currency scale rather than true multi-currency amounts. This assumption should be documented explicitly before applying regex stripping (Q18).
- **A-7 (Missingness vs Brief Estimate):** Brief Section 5 states "~6% each" in 6 columns. Actual deduped missingness ranges from **3.95%** (`decision_maker_engagement_score`) and **4.38%** (`company_size_employees`) to **6.62%** (`sales_cycle_days`), **7.07%** (`industry`), **7.15%** (`customer_satisfaction_score`), and **8.35%** (`deal_amount_quoted`).
- **A-8 (Ambiguous Date Strings):** 163 deduped `DD-MM-YYYY` rows and 150 deduped `MM/DD/YYYY` rows have both day and month ≤ 12. Format inference must enforce delimiter-specific conventions (`-` with 4-digit year at end → DMY; `/` with 4-digit year at end → MDY) as proven by the unambiguous rows (`> 12`), rather than relying on unguided row-by-row inference.
- **A-9 (Unmentioned Target & Feature Anomalies):**
  - **1,570 / 3,106** deduped `Lost` deals carry `final_deal_revenue > 0` (up to `53,149.39` raw), and **75 / 2,394** deduped `Won` deals carry `final_deal_revenue == 0`. No business rule in the brief explains partial/salvage revenue on Lost deals or zero-value Won deals.
  - `company_size_employees` has **15 negative** and **52 fractional** values; `sales_cycle_days` has **22 negative** and **41 fractional** values; `deal_amount_quoted` has **24 negative** values and extreme positives up to `9,986,766.31` (33 deduped > 2M).
  - `sales_rep_id` is an integer ID (`1001`–`1119`) and Q46 only explicitly instructs dropping `deal_id`; modeling `sales_rep_id` as a continuous numeric value vs categorical vs dropping it is an important design choice left unspecified.
  - `deal_stage`, `sales_cycle_days`, `discount_offered_percent`, and `customer_satisfaction_score` may raise **prediction-time availability / leakage questions** depending on the assumed scoring point in the sales funnel (flagged broadly in Q85).

### Notebook Wording, Template Artifacts & Pipeline Ordering
- **A-10 (`decision_maker_engagement_score` Misdescribed as "binary flag"):** Q95 calls `decision_maker_engagement_score` a "binary flag", whereas in `sales_deals_revenue.csv` it is a **continuous float from `0.0` to `10.0`** (101 unique values). (`renewal_flag` is binary.)
- **A-11 (Mild Class Imbalance):** Q87–Q88 describe the dataset as imbalanced with `Won` as the minority class. `Won` is indeed the minority class, but the imbalance is mild (**43.53% Won vs 56.47% Lost**, ratio **1.30:1** after deduplication).
- **A-12 (Cross-Reference & Terminology Artifacts):**
  - Q23 hint says "Section 2, Question 2" (actually Q11).
  - Q80 calls Section 15's tuned-looking Random Forest (`n_estimators=300, max_depth=10`) "default-hyperparameter".
  - Q40 ("response/event rate"), Q67 ("minority/event class"), and Q99 ("customer/applicant profile … very high risk") retain generic cross-domain capstone template phrasing.
- **A-13 (Preprocessing & Ordering Tensions):**
  - Q25 hint allows fitting `SimpleImputer` on the full dataset prior to splitting; for strict leakage-free production pipelines, `SimpleImputer` should be fit on the training fold only (consistent with Q51/Q70).
  - Q82 runs `cross_val_score` across the entire `X_clf` feature set (after already tuning hyperparameters on the train split in Q79).
  - Q95 (interaction feature) and Q96–Q97 (skewness / `np.log1p` transform) appear in Section 30, *after* model comparisons (Sections 18, 23), tuning (Section 24), and model saving (Q86).
  - Q25 specifies imputing categorical missing values with the mode, while Q31 imputes failed date parses with the median date; note that `date_of_deal_creation` has **0 empty rows**, so median fallback only triggers if a parser fails.
