# HCL Sales Intelligence & Revenue Forecasting — Final Project Completeness Audit

**Audit Status:** Read-only audit completed (no frozen files, models, datasets, or notebooks modified)  
**Project Directory:** `HCL_Sales_ML_Project/`  
**GitHub Repository:** `https://github.com/divyanshukumartiwari71-rgb/HCL_Sales_ML_Project` (`main` @ `7f5aba2a00f721a876678571cad58ccb90e8cd14`)  
**Frozen Integrity Check:** **20 / 20** frozen files verified byte-for-byte unchanged (SHA-256)

---

## 1. PASS / FAIL Summary Table

| # | Requirement / Audit Area | Verdict | Verified Evidence |
| --- | --- | :---: | --- |
| 1 | Original ZIP (`Sales - Copy/`) import parity | **PASS** | All **3/3** files present and byte-for-byte identical (SHA-256) to `All Projects wo solution.zip`: `sales_deals_revenue.csv` (814,146 B), `sales_ML_Project_QUESTIONS.ipynb` (87,171 B), `sales_Project_Brief.docx` (14,212 B). |
| 2 | Brief companion file (`sales_ML_Project_SOLUTIONS.ipynb`) | **MISSING (External)** | Mentioned in Brief Section 8, but absent from the source archive (`All Projects wo solution.zip`). Not fabricated. |
| 3 | Brief CRM native probability-to-close baseline column | **MISSING (External)** | Referenced in Brief Sections 1/2.3, but absent from `sales_deals_revenue.csv`. Disclosed honestly in all reports and `README.md`. |
| 4 | Project folder structure & empty folders | **PASS (1 Minor Note)** | 13 non-`.git`/`.venv` directories exist. **`outputs/screenshots/` is empty** (unused; ignored by Git since empty). |
| 5 | Python modules complete, valid & executable | **PASS** | All **7** files (`config.py` + `src/__init__.py`, `preprocessing.py`, `classification.py`, `regression.py`, `evaluation.py`, `predict.py`) parse cleanly via AST; **0** `NotImplementedError`, **0** `TODO`; 4 runnable CLI entry points (`if __name__ == "__main__"`). |
| 6 | Both original & executed notebooks present & intact | **PASS** | `sales_ML_Project_QUESTIONS.ipynb` (`238` cells, `0` outputs); `sales_ML_Project_EXECUTED.ipynb` (`238` cells, **100% identical markdown**, `0` error cells, `0` unexecuted code cells, **`20` PNG charts**, **`14` HTML tables**). |
| 7 | Local original & cleaned CSV datasets present | **PASS** | `data/raw/sales_deals_revenue.csv` (`5,566 × 25`, 814,146 B, SHA-256 unchanged); `data/processed/sales_deals_cleaned.csv` (`5,500 × 37`, 1,223,915 B, `5,500` unique `deal_id`). |
| 8 | Trained models (`models/*.joblib`) | **PASS** | **15 / 15** serialized sklearn `Pipeline` / `VotingClassifier` artifacts present locally and on GitHub. |
| 9 | Output graphs & metrics | **PASS** | **14 / 14** valid PNGs in `outputs/graphs/`; **19** core metric/audit files in `outputs/metrics/` (+ 2 local-only Q86 demo joblibs). |
| 10 | Final reports (DOCX & PDF) & audit docs | **PASS** | `HCL_Sales_ML_Major_Project_Report.docx` (1,332,961 B, `20` images, `24` tables) & `.pdf` (1,651,944 B, `19` pages); `project_requirements_audit.md`, `model_validation_audit.md`, `notebook_execution_summary.md`, `sales_Project_Brief.docx` all present. |
| 11 | `README.md` accuracy & broken-reference check | **PASS** | **0** broken local path references in `README.md` or any `report/*.md`. Live GitHub URL, `data/raw/` placement step, dataset-exclusion note, and CRM-baseline disclaimer all present. |
| 12 | `requirements.txt` completeness | **PASS (1 Minor Note)** | Covers all **6/6** third-party imports in `src/*.py` (`joblib`, `matplotlib`, `numpy`, `pandas`, `seaborn`, `sklearn`) plus `scipy`, `jupyter`, `ipykernel`. Note: versions are **unpinned** (recommend lockfile for reproducing exact `scikit-learn 1.10.0` pickles). |
| 13 | Temporary / cache / demo files check | **PASS (Minor Hygiene Note)** | Local `__pycache__/` + `src/__pycache__/` (`7` `.pyc` files) and `outputs/metrics/nb_q86_*.joblib` (`2` files, ~14.93 MB total) exist locally — all **properly excluded from Git**. |
| 14 | Fresh-user setup & reproducibility | **PASS (Conditional)** | Fresh clone runs immediately for inspection, docs, graphs, metrics, and loading saved `.joblib` models. Re-running `src.*` pipelines or notebooks requires supplying `data/raw/sales_deals_revenue.csv` locally (intentionally excluded from public GitHub). |
| 15 | GitHub repository contents & dataset exclusion | **PASS** | **66** blobs live; HEAD matches local `7f5aba2a...8cd14`; **15/15** models, **14/14** graphs, **2/2** notebooks, **6/6** reports, `README.md`, `requirements.txt`, `.gitignore` present; **0** `data/` CSVs, **0** `.venv/`/`__pycache__`/`.env`/`nb_q86_*` exposed. |
| 16 | Frozen artifact SHA-256 integrity | **PASS** | **20 / 20** frozen files verified unchanged. |

---

## 2. Missing Files & External Gaps

1. **`sales_ML_Project_SOLUTIONS.ipynb` (External — not in source ZIP):** Listed in `sales_Project_Brief.docx` Section 8, but excluded from `All Projects wo solution.zip`. Cannot be imported because it was never provided.
2. **CRM native probability-to-close score column (External — not in raw CSV):** Referenced in the brief, absent from `sales_deals_revenue.csv`. Honestly documented as *Not Comparable* across `README.md`, audits, notebook `Q67`, and final reports.
3. **`outputs/screenshots/` contents (Empty folder):** Created per initial scaffold specification and currently empty. If your LMS submission requires UI/execution screenshots, capture 2–4 clean screenshots (e.g., Jupyter executed output, GitHub repo page, terminal validation summary) before final upload.

No required code, model, metric, graph, notebook, dataset, or report file created by this project is missing.

---

## 3. Local Hygiene & Optional Corrections (Before Final LMS Zip / Polish)

| Priority | Item | Recommended Action |
| :---: | --- | --- |
| Low | `outputs/screenshots/` is empty | Either add 2–4 genuine verification screenshots (Jupyter notebook, GitHub repo, CLI validation) or omit empty folder from the LMS ZIP. |
| Low | Local `__pycache__/` & `src/__pycache__/` (`7` `.pyc` files) | Safe to ignore (already excluded by `.gitignore`) or exclude when building an LMS submission ZIP. |
| Low | `outputs/metrics/nb_q86_best_reg.joblib` (14.9 MB) & `nb_q86_best_clf.joblib` (2.1 KB) | Notebook Q86 demo artifacts kept outside frozen `models/` and excluded from Git. Leave out of any LMS ZIP to avoid confusing graders with duplicate models. |
| Low | Unpinned `requirements.txt` | Optional: add `requirements-lock.txt` (`pip freeze`) if exact `scikit-learn 1.10.0` pickle compatibility is needed on another machine. |
| Low | `README.md` minor sync | Optional: commit `report/final_project_completeness_audit.md` to GitHub after review and add a 1-line link in `README.md`. |
| Info | `models/reg_random_forest.joblib` (52.3 MB) | Above GitHub's 50 MB advisory warning (under 100 MB hard limit); pushed cleanly and accessible on GitHub. |

**Required critical corrections:** **None.** Every core technical, reproducibility, honesty, and GitHub-privacy requirement passes.

---

## 4. Final Recommended LMS Submission File List

Depending on your LMS upload limit, submit **either** the concise core package **or** a clean ZIP containing all non-cache project files (excluding `.venv/`, `.git/`, `__pycache__/`, and `outputs/metrics/nb_q86_*.joblib`):

### Recommended Core Submission Bundle (Direct Upload / Light ZIP)
1. **Final Report (PDF):** `report/HCL_Sales_ML_Major_Project_Report.pdf` *(1.65 MB, 19 pages — primary submission document)*
2. **Final Report (DOCX):** `report/HCL_Sales_ML_Major_Project_Report.docx` *(1.33 MB — editable copy)*
3. **Executed Notebook:** `notebooks/sales_ML_Project_EXECUTED.ipynb` *(all `102/102` questions executed with embedded tables & 20 charts)*
4. **Original Questions Notebook:** `notebooks/sales_ML_Project_QUESTIONS.ipynb` *(unmodified reference)*
5. **Source Code Package:** `config.py`, `requirements.txt`, `README.md`, `src/__init__.py`, `src/preprocessing.py`, `src/classification.py`, `src/regression.py`, `src/evaluation.py`, `src/predict.py`
6. **Datasets (for LMS / private grading only — NOT on public GitHub):**
   - `data/raw/sales_deals_revenue.csv` *(814 KB)*
   - `data/processed/sales_deals_cleaned.csv` *(1.22 MB)*
7. **Key Evaluation Evidence:**
   - `outputs/metrics/` *(19 core CSV/JSON files — exclude `nb_q86_*.joblib`)*
   - `outputs/graphs/` *(14 PNG charts)*
   - `report/project_requirements_audit.md`, `report/model_validation_audit.md`, `report/notebook_execution_summary.md`, `report/final_project_completeness_audit.md`
8. **GitHub Repository Link (paste into LMS text box):**
   - `https://github.com/divyanshukumartiwari71-rgb/HCL_Sales_ML_Project`

### Optional (Include if LMS File-Size Limit Allows)
- `models/best_classifier.joblib` (7.4 KB) & `models/best_regressor.joblib` (6.5 MB) — or all 15 frozen models in `models/` (~105 MB total; already accessible via GitHub).

### Explicitly Exclude from LMS ZIP
- `.venv/` (virtual environment)
- `.git/` (repository internals)
- `__pycache__/` and `src/__pycache__/`
- `outputs/metrics/nb_q86_best_clf.joblib` and `outputs/metrics/nb_q86_best_reg.joblib` (notebook Q86 demo duplicates)
