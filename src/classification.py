"""Classification modeling pipeline for ``deal_won`` prediction.

Trains and evaluates all five required classification algorithms from the
project brief and notebook (all fitted strictly inside leakage-safe sklearn
Pipelines on training data only):

1. Logistic Regression (scaled) — baseline + ``class_weight='balanced'`` check
2. Decision Tree Classifier (unscaled) — ``max_depth=6`` + ``max_depth=None`` overfit check
3. Random Forest Classifier (unscaled) — ``n_estimators=300, max_depth=10`` + 5-fold GridSearchCV
4. K-Nearest Neighbours Classifier (scaled) — ``k=5`` + odd-k sweep ``1..25``
5. Gaussian Naive Bayes (scaled)

Also evaluates:
- Soft Voting Ensemble (LR + RF + NB; Q100)
- Majority-class Dummy baseline (explicitly NOT the CRM native score)
- Partner / Event / all ``lead_source`` channel-level breakdown
- Decision threshold sweep (0.1 to 0.9; Q89)
- Permutation importance vs impurity-based feature importance (Q90)
- 5-fold cross-validation stability check (Q82) and 3-seed split stability (Q98)
- Sensitivity check comparing ``strict_pre_outcome=False`` and ``log1p`` on
  ``deal_amount_quoted`` (transparently labeled, does not replace primary models)

Run directly:

    python -m src.classification
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config
from src.evaluation import (
    evaluate_classification,
    evaluate_classification_by_channel,
    plot_channel_performance,
    plot_classification_comparison,
    plot_confusion_matrix,
    plot_feature_importance_comparison,
    plot_knn_elbow,
    plot_pr_curve,
    plot_roc_curves,
    plot_threshold_sweep,
    save_dataframe,
    save_metrics,
)
from src.preprocessing import build_preprocessor, prepare_features


def build_classifiers(
    numeric_features: list[str],
    categorical_features: list[str],
    random_state: int = config.RANDOM_STATE,
) -> dict[str, Pipeline]:
    """Initialize the five required classification algorithms inside leakage-safe Pipelines."""
    # Only scale features for linear, distance, and Gaussian models; trees ignore scale.
    return {
        "Logistic Regression": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=True)),
                ("model", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=False)),
                ("model", DecisionTreeClassifier(max_depth=6, random_state=random_state)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=False)),
                ("model", RandomForestClassifier(n_estimators=300, max_depth=10, random_state=random_state, n_jobs=-1)),
            ]
        ),
        "KNN": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=True)),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Naive Bayes": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=True)),
                ("model", GaussianNB()),
            ]
        ),
    }


def _build_log1p_rf_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    random_state: int = config.RANDOM_STATE,
) -> Pipeline:
    """Build an RF pipeline applying ``log1p`` strictly to ``deal_amount_quoted``."""
    other_num = [c for c in numeric_features if c != "deal_amount_quoted"]
    transformers: list[tuple[str, Any, list[str]]] = [
        ("num_other", SimpleImputer(strategy="median"), other_num),
        (
            "cat",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
                ]
            ),
            categorical_features,
        ),
    ]
    if "deal_amount_quoted" in numeric_features:
        transformers.insert(
            0,
            (
                "num_log_quoted",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("log1p", FunctionTransformer(np.log1p, validate=False)),
                    ]
                ),
                ["deal_amount_quoted"],
            ),
        )
    return Pipeline(
        [
            ("preprocessor", ColumnTransformer(transformers=transformers, remainder="drop")),
            ("model", RandomForestClassifier(n_estimators=300, max_depth=10, random_state=random_state, n_jobs=-1)),
        ]
    )


def save_model(model: Any, output_path: Path) -> None:
    """Serialize a trained classification Pipeline to disk using joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)


def _format_metric_row(name: str, model_type: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": name,
        "model_type": model_type,
        "accuracy": round(metrics["accuracy"], 4),
        "precision": round(metrics["precision"], 4),
        "recall": round(metrics["recall"], 4),
        "f1": round(metrics["f1"], 4),
        "roc_auc": round(metrics["roc_auc"], 4),
        "pr_auc": round(metrics["pr_auc"], 4),
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tp": metrics["tp"],
    }


def _extract_feature_names(pipeline: Pipeline) -> list[str]:
    pre = pipeline.named_steps["preprocessor"]
    raw_names = list(pre.get_feature_names_out())
    return [n.replace("num__", "").replace("cat__", "") for n in raw_names]


def run_classification_pipeline() -> dict[str, Any]:
    """Execute end-to-end classification training, tuning, evaluation, and saving."""
    config.ensure_directories()
    df = pd.read_csv(config.CLEANED_DATA_FILE)

    # Primary strict pre-outcome split (excludes IDs, audit flags, cross-target, post-outcome risks)
    splits = prepare_features(
        df,
        task="classification",
        strict_pre_outcome=True,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
    )
    X_train, X_test = splits["X_train"], splits["X_test"]
    y_train, y_test = splits["y_train"], splits["y_test"]
    num_f, cat_f = splits["numeric_features"], splits["categorical_features"]
    test_lead_source = df.loc[X_test.index, "lead_source"]

    rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    roc_payload: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    # Dummy baseline checks class imbalance floor; it is NOT the CRM native score.
    dummy = Pipeline(
        [
            ("preprocessor", build_preprocessor(num_f, cat_f, scale_numeric=False)),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]
    )
    dummy.fit(X_train, y_train)
    dummy_m = evaluate_classification(y_test, dummy.predict(X_test), dummy.predict_proba(X_test)[:, 1])
    rows.append(_format_metric_row("Dummy Majority Baseline", "baseline", dummy_m))

    # 2. Five required classification algorithms
    candidates = build_classifiers(num_f, cat_f, random_state=config.RANDOM_STATE)
    dt_overfit_check: dict[str, Any] = {}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        m = evaluate_classification(y_test, y_pred, y_prob)
        rows.append(_format_metric_row(name, "required_classifier", m))
        fitted_models[name] = pipe
        roc_payload[name] = (y_test.to_numpy(), y_prob, m["roc_auc"])

        if name == "Decision Tree":
            train_acc_6 = float((pipe.predict(X_train) == y_train).mean())
            dt_unlim = Pipeline(
                [
                    ("preprocessor", build_preprocessor(num_f, cat_f, scale_numeric=False)),
                    ("model", DecisionTreeClassifier(max_depth=None, random_state=config.RANDOM_STATE)),
                ]
            )
            dt_unlim.fit(X_train, y_train)
            train_acc_unlim = float((dt_unlim.predict(X_train) == y_train).mean())
            test_acc_unlim = float((dt_unlim.predict(X_test) == y_test).mean())
            dt_overfit_check = {
                "max_depth_6_train_acc": round(train_acc_6, 4),
                "max_depth_6_test_acc": round(m["accuracy"], 4),
                "max_depth_6_gap": round(train_acc_6 - m["accuracy"], 4),
                "unlimited_train_acc": round(train_acc_unlim, 4),
                "unlimited_test_acc": round(test_acc_unlim, 4),
                "unlimited_gap": round(train_acc_unlim - test_acc_unlim, 4),
            }

    # 3. KNN odd-k sweep (Q62)
    elbow_rows: list[dict[str, Any]] = []
    for k in range(1, 26, 2):
        knn_k = Pipeline(
            [
                ("preprocessor", build_preprocessor(num_f, cat_f, scale_numeric=True)),
                ("model", KNeighborsClassifier(n_neighbors=k)),
            ]
        )
        knn_k.fit(X_train, y_train)
        km = evaluate_classification(y_test, knn_k.predict(X_test), knn_k.predict_proba(X_test)[:, 1])
        elbow_rows.append(
            {"k": k, "accuracy": round(km["accuracy"], 4), "f1": round(km["f1"], 4), "roc_auc": round(km["roc_auc"], 4)}
        )
    elbow_df = pd.DataFrame(elbow_rows)
    save_dataframe(elbow_df, config.METRICS_DIR / "clf_knn_elbow.csv")
    plot_knn_elbow(elbow_df)

    # 4. Class imbalance handling: Logistic Regression with class_weight='balanced' (Q87)
    lr_bal = Pipeline(
        [
            ("preprocessor", build_preprocessor(num_f, cat_f, scale_numeric=True)),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=config.RANDOM_STATE)),
        ]
    )
    lr_bal.fit(X_train, y_train)
    lr_bal_m = evaluate_classification(y_test, lr_bal.predict(X_test), lr_bal.predict_proba(X_test)[:, 1])
    rows.append(_format_metric_row("Logistic Regression (Balanced)", "imbalance_variant", lr_bal_m))
    fitted_models["Logistic Regression (Balanced)"] = lr_bal
    roc_payload["LR (Balanced)"] = (y_test.to_numpy(), lr_bal.predict_proba(X_test)[:, 1], lr_bal_m["roc_auc"])

    # 5. Hyperparameter tuning: 5-fold GridSearchCV on Random Forest Classifier (Q79-Q80)
    rf_grid = GridSearchCV(
        estimator=Pipeline(
            [
                ("preprocessor", build_preprocessor(num_f, cat_f, scale_numeric=False)),
                ("model", RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=-1)),
            ]
        ),
        param_grid={
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [6, 10, 14],
            "model__class_weight": [None, "balanced"],
        },
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE),
        scoring="f1",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    best_rf_pipe: Pipeline = rf_grid.best_estimator_
    rf_tuned_m = evaluate_classification(
        y_test, best_rf_pipe.predict(X_test), best_rf_pipe.predict_proba(X_test)[:, 1]
    )
    rows.append(_format_metric_row("Random Forest (Tuned)", "tuned_variant", rf_tuned_m))
    fitted_models["Random Forest (Tuned)"] = best_rf_pipe
    roc_payload["RF (Tuned)"] = (y_test.to_numpy(), best_rf_pipe.predict_proba(X_test)[:, 1], rf_tuned_m["roc_auc"])

    # 6. Soft Voting Ensemble: LR + RF + NB (Q100)
    voter = VotingClassifier(
        estimators=[
            (
                "lr",
                Pipeline(
                    [
                        ("preprocessor", build_preprocessor(num_f, cat_f, scale_numeric=True)),
                        ("model", LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)),
                    ]
                ),
            ),
            (
                "rf",
                Pipeline(
                    [
                        ("preprocessor", build_preprocessor(num_f, cat_f, scale_numeric=False)),
                        ("model", RandomForestClassifier(n_estimators=300, max_depth=10, random_state=config.RANDOM_STATE, n_jobs=-1)),
                    ]
                ),
            ),
            (
                "nb",
                Pipeline(
                    [
                        ("preprocessor", build_preprocessor(num_f, cat_f, scale_numeric=True)),
                        ("model", GaussianNB()),
                    ]
                ),
            ),
        ],
        voting="soft",
    )
    voter.fit(X_train, y_train)
    voter_m = evaluate_classification(y_test, voter.predict(X_test), voter.predict_proba(X_test)[:, 1])
    rows.append(_format_metric_row("Voting Ensemble (LR+RF+NB)", "ensemble", voter_m))
    fitted_models["Voting Ensemble (LR+RF+NB)"] = voter
    roc_payload["Voting (LR+RF+NB)"] = (y_test.to_numpy(), voter.predict_proba(X_test)[:, 1], voter_m["roc_auc"])

    # Build consolidated comparison table sorted by F1 descending (Q66)
    comparison_df = pd.DataFrame(rows).sort_values(["f1", "roc_auc"], ascending=[False, False]).reset_index(drop=True)
    save_dataframe(comparison_df, config.METRICS_DIR / "clf_model_comparison.csv")

    # Select best overall model strictly by test F1 (tie-break ROC-AUC), excluding dummy baseline
    non_baseline = comparison_df[comparison_df["model_type"] != "baseline"]
    best_model_name = str(non_baseline.iloc[0]["model"])
    best_model = fitted_models[best_model_name]
    best_pred = best_model.predict(X_test)
    best_prob = best_model.predict_proba(X_test)[:, 1]
    best_metrics = evaluate_classification(y_test, best_pred, best_prob)

    # Also identify best among the 5 core untuned classifiers
    core_only = comparison_df[comparison_df["model_type"] == "required_classifier"]
    best_core_name = str(core_only.iloc[0]["model"])

    # 7. Save models to models/
    save_model(best_model, config.MODELS_DIR / "best_classifier.joblib")
    model_filenames = {
        "Logistic Regression": "clf_logistic_regression.joblib",
        "Decision Tree": "clf_decision_tree.joblib",
        "Random Forest": "clf_random_forest.joblib",
        "KNN": "clf_knn.joblib",
        "Naive Bayes": "clf_naive_bayes.joblib",
        "Logistic Regression (Balanced)": "clf_logistic_regression_balanced.joblib",
        "Random Forest (Tuned)": "clf_random_forest_tuned.joblib",
        "Voting Ensemble (LR+RF+NB)": "clf_voting_ensemble.joblib",
    }
    for m_name, fname in model_filenames.items():
        save_model(fitted_models[m_name], config.MODELS_DIR / fname)

    # 8. Save test-set predictions (with deal_id and lead_source for auditability)
    preds_df = pd.DataFrame(
        {
            "deal_id": splits["deal_id_test"].values,
            "lead_source": test_lead_source.values,
            "actual_deal_won": y_test.values,
            "predicted_deal_won": best_pred,
            "predicted_prob_won": np.round(best_prob, 6),
        }
    )
    save_dataframe(preds_df, config.METRICS_DIR / "clf_test_predictions.csv")

    # 9. Channel-level evaluation (focus: Partner & Event)
    channel_df = evaluate_classification_by_channel(test_lead_source, y_test, best_pred, best_prob)
    save_dataframe(channel_df, config.METRICS_DIR / "clf_channel_metrics_best.csv")

    # Also compute channel metrics across all 5 core classifiers for Partner & Event comparison
    channel_all_rows: list[dict[str, Any]] = []
    for name in ("Logistic Regression", "Decision Tree", "Random Forest", "KNN", "Naive Bayes"):
        p = fitted_models[name]
        cdf = evaluate_classification_by_channel(
            test_lead_source, y_test, p.predict(X_test), p.predict_proba(X_test)[:, 1]
        )
        cdf.insert(0, "model", name)
        channel_all_rows.append(cdf)
    save_dataframe(pd.concat(channel_all_rows, ignore_index=True), config.METRICS_DIR / "clf_channel_metrics_all_models.csv")

    # Exploratory Q89 sweep on X_test; do not report t=0.4 as a validation-selected threshold.
    sweep_rows: list[dict[str, Any]] = []
    for thr in np.round(np.arange(0.1, 1.0, 0.1), 1):
        yp = (best_prob >= thr).astype(int)
        tm = evaluate_classification(y_test, yp, best_prob)
        sweep_rows.append(
            {
                "threshold": float(thr),
                "accuracy": round(tm["accuracy"], 4),
                "precision": round(tm["precision"], 4),
                "recall": round(tm["recall"], 4),
                "f1": round(tm["f1"], 4),
                "predicted_positive_rate": round(float(yp.mean()), 4),
            }
        )
    sweep_df = pd.DataFrame(sweep_rows)
    save_dataframe(sweep_df, config.METRICS_DIR / "clf_threshold_sweep.csv")

    # 11. Feature importance: RF impurity + permutation importance on best model + LR coefs
    rf_pipe = fitted_models["Random Forest"]
    rf_feat_names = _extract_feature_names(rf_pipe)
    rf_imp_df = pd.DataFrame(
        {
            "feature": rf_feat_names,
            "gini_importance": rf_pipe.named_steps["model"].feature_importances_,
        }
    ).sort_values("gini_importance", ascending=False)
    save_dataframe(rf_imp_df, config.METRICS_DIR / "clf_rf_feature_importance.csv")

    # Evaluate permutation importance post-hoc on X_test (not used for feature selection).
    perm_res = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=10,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": list(X_test.columns),
            "perm_importance_mean": perm_res.importances_mean,
            "perm_importance_std": perm_res.importances_std,
        }
    ).sort_values("perm_importance_mean", ascending=False)
    save_dataframe(perm_df, config.METRICS_DIR / "clf_permutation_importance_best.csv")

    # Logistic Regression top coefficients
    lr_pipe = fitted_models["Logistic Regression"]
    lr_feat_names = _extract_feature_names(lr_pipe)
    lr_coefs = lr_pipe.named_steps["model"].coef_[0]
    lr_coef_df = pd.DataFrame(
        {
            "feature": lr_feat_names,
            "coefficient": lr_coefs,
            "abs_coefficient": np.abs(lr_coefs),
        }
    ).sort_values("abs_coefficient", ascending=False)
    save_dataframe(lr_coef_df, config.METRICS_DIR / "clf_lr_coefficients.csv")

    # 12. Stability checks: 5-fold CV (train split to avoid test peeking) & 3-seed split check (Q82, Q98)
    cv_scores = cross_val_score(
        best_model,
        X_train,
        y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE),
        scoring="f1",
        n_jobs=-1,
    )
    seed_f1s: dict[str, float] = {}
    for seed in (1, 2, 3):
        sp_s = prepare_features(df, task="classification", strict_pre_outcome=True, random_state=seed)
        m_seed = build_classifiers(sp_s["numeric_features"], sp_s["categorical_features"], random_state=seed)[best_core_name]
        m_seed.fit(sp_s["X_train"], sp_s["y_train"])
        sm = evaluate_classification(sp_s["y_test"], m_seed.predict(sp_s["X_test"]), m_seed.predict_proba(sp_s["X_test"])[:, 1])
        seed_f1s[f"seed_{seed}"] = round(sm["f1"], 4)

    # 13. Sensitivity checks (explicitly supplementary, DO NOT replace primary strict model)
    sp_full = prepare_features(df, task="classification", strict_pre_outcome=False, random_state=config.RANDOM_STATE)
    rf_full = build_classifiers(sp_full["numeric_features"], sp_full["categorical_features"])["Random Forest"]
    rf_full.fit(sp_full["X_train"], sp_full["y_train"])
    rf_full_m = evaluate_classification(
        sp_full["y_test"], rf_full.predict(sp_full["X_test"]), rf_full.predict_proba(sp_full["X_test"])[:, 1]
    )

    rf_log = _build_log1p_rf_pipeline(num_f, cat_f, random_state=config.RANDOM_STATE)
    rf_log.fit(X_train, y_train)
    rf_log_m = evaluate_classification(y_test, rf_log.predict(X_test), rf_log.predict_proba(X_test)[:, 1])

    # 14. Generate graphs
    plot_classification_comparison(comparison_df)
    plot_roc_curves(roc_payload)
    plot_pr_curve(y_test.to_numpy(), best_prob, best_model_name)
    plot_confusion_matrix(y_test.to_numpy(), best_pred, best_model_name)
    plot_channel_performance(channel_df, best_model_name)
    plot_threshold_sweep(sweep_df, best_model_name)
    plot_feature_importance_comparison(
        rf_imp_df,
        "Top 15 Features — Random Forest Classifier (Gini Importance)",
        "gini_importance",
        config.GRAPHS_DIR / "clf_feature_importance.png",
    )
    plot_feature_importance_comparison(
        perm_df,
        f"Permutation Importance (F1 Drop) — {best_model_name}",
        "perm_importance_mean",
        config.GRAPHS_DIR / "clf_permutation_importance.png",
    )

    # Target benchmark assessment (honest — never manipulate!)
    target_checks = {
        "accuracy_target_0.80_met": bool(best_metrics["accuracy"] >= 0.80),
        "roc_auc_target_0.76_met": bool(best_metrics["roc_auc"] >= 0.76),
        "f1_target_0.75_met": bool(best_metrics["f1"] >= 0.75),
        "crm_baseline_status": (
            "NOT COMPARED — No CRM native probability-to-close column exists in "
            "sales_deals_revenue.csv. Cannot claim the CRM baseline was beaten."
        ),
    }

    summary = {
        "task": "classification",
        "target": config.CLASSIFICATION_TARGET,
        "strict_pre_outcome": True,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "numeric_features": num_f,
        "categorical_features": cat_f,
        "best_core_model": best_core_name,
        "best_overall_model": best_model_name,
        "best_overall_metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in best_metrics.items()},
        "rf_gridsearch_best_params": rf_grid.best_params_,
        "rf_gridsearch_best_cv_f1": round(float(rf_grid.best_score_), 4),
        "decision_tree_overfitting_check": dt_overfit_check,
        "best_model_5fold_cv_f1_train": {
            "mean": round(float(cv_scores.mean()), 4),
            "std": round(float(cv_scores.std()), 4),
            "folds": [round(float(x), 4) for x in cv_scores],
        },
        "best_core_3seed_test_f1": seed_f1s,
        "sensitivity_checks_supplementary": {
            "rf_strict_pre_outcome_false": {
                "accuracy": round(rf_full_m["accuracy"], 4),
                "f1": round(rf_full_m["f1"], 4),
                "roc_auc": round(rf_full_m["roc_auc"], 4),
                "note": "Adds deal_stage, sales_cycle_days, customer_satisfaction_score (post-outcome risk).",
            },
            "rf_log1p_deal_amount_quoted": {
                "accuracy": round(rf_log_m["accuracy"], 4),
                "f1": round(rf_log_m["f1"], 4),
                "roc_auc": round(rf_log_m["roc_auc"], 4),
            },
        },
        "target_benchmarks": target_checks,
        "focus_channel_metrics_best_model": channel_df[channel_df["is_focus_channel"]].to_dict(orient="records"),
    }
    save_metrics(summary, config.METRICS_DIR / "clf_summary.json")
    return summary


if __name__ == "__main__":
    out = run_classification_pipeline()
    print(f"CLF_DONE | BEST={out['best_overall_model']} | METRICS={out['best_overall_metrics']}")
    print(f"RF_GRID_BEST={out['rf_gridsearch_best_params']} | CV_F1={out['rf_gridsearch_best_cv_f1']}")
    print(f"TARGETS={out['target_benchmarks']}")
