"""Regression modeling pipeline for ``final_deal_revenue`` forecasting.

Follows the project brief and notebook Q69–Q78 / Q81:
- **Primary scope:** ALL deals (``n = 5,500``), predicting unconditional
  expected realized revenue without leaking ``deal_won`` (unknown at
  prediction time).
- **Four required regression algorithms** (all inside leakage-safe sklearn
  Pipelines fitted strictly on training data):
  1. Linear Regression (scaled)
  2. Decision Tree Regressor (unscaled, ``max_depth=8``)
  3. Random Forest Regressor (unscaled, ``n_estimators=300, max_depth=12``) + GridSearchCV
  4. KNN Regressor (scaled, ``n_neighbors=7``)
- **Finance heuristic baseline:** ``deal_amount_quoted * train_win_rate``
  (missing quotes imputed with train median), evaluated on the exact same
  held-out test set.
- **Supplementary diagnostics (explicitly labeled, do NOT replace primary):**
  - ``Won``-only regression evaluation across all 4 algorithms.
  - ``log1p``-transformed ``deal_amount_quoted`` RF Regressor check.
  - ``strict_pre_outcome=False`` RF Regressor check.

Run directly:

    python -m src.regression
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

import config
from src.evaluation import (
    evaluate_regression,
    evaluate_regression_by_channel,
    plot_actual_vs_predicted,
    plot_feature_importance_comparison,
    plot_regression_comparison,
    plot_residuals,
    plot_won_only_vs_all,
    save_dataframe,
    save_metrics,
)
from src.preprocessing import build_preprocessor, prepare_features


def build_regressors(
    numeric_features: list[str],
    categorical_features: list[str],
    random_state: int = config.RANDOM_STATE,
) -> dict[str, Pipeline]:
    """Initialize the four required regression algorithms inside leakage-safe Pipelines."""
    return {
        "Linear Regression": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=True)),
                ("model", LinearRegression()),
            ]
        ),
        "Decision Tree Regressor": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=False)),
                ("model", DecisionTreeRegressor(max_depth=8, random_state=random_state)),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=False)),
                ("model", RandomForestRegressor(n_estimators=300, max_depth=12, random_state=random_state, n_jobs=-1)),
            ]
        ),
        "KNN Regressor": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=True)),
                ("model", KNeighborsRegressor(n_neighbors=7)),
            ]
        ),
    }


def _build_log1p_rf_regressor(
    numeric_features: list[str],
    categorical_features: list[str],
    random_state: int = config.RANDOM_STATE,
) -> Pipeline:
    """Build an RF regressor applying ``log1p`` strictly to ``deal_amount_quoted``."""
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
            ("model", RandomForestRegressor(n_estimators=300, max_depth=12, random_state=random_state, n_jobs=-1)),
        ]
    )


def save_model(model: Any, output_path: Path) -> None:
    """Serialize a trained regression Pipeline to disk using joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)


def _extract_feature_names(pipeline: Pipeline) -> list[str]:
    raw_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    return [n.replace("num__", "").replace("cat__", "") for n in raw_names]


def run_regression_pipeline() -> dict[str, Any]:
    """Execute end-to-end regression training, tuning, evaluation, and saving."""
    config.ensure_directories()
    df = pd.read_csv(config.CLEANED_DATA_FILE)

    # Primary benchmark uses all deals (Won + Lost) so deal_won is not required at inference time.
    splits = prepare_features(
        df,
        task="regression",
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

    # Fit win rate and median quote on training rows only to avoid test leakage in the heuristic.
    train_win_rate = float((df.loc[X_train.index, "deal_won"] == "Won").mean())
    train_quote_med = float(X_train["deal_amount_quoted"].median())
    heuristic_pred = X_test["deal_amount_quoted"].fillna(train_quote_med).to_numpy(dtype=float) * train_win_rate
    h_metrics = evaluate_regression(y_test, heuristic_pred)
    rows.append(
        {
            "model": "Flat Win-Rate Heuristic",
            "model_type": "finance_baseline",
            "r2": round(h_metrics["r2"], 4),
            "rmse": round(h_metrics["rmse"], 2),
            "mae": round(h_metrics["mae"], 2),
        }
    )

    # 2. Four required regression algorithms
    candidates = build_regressors(num_f, cat_f, random_state=config.RANDOM_STATE)
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        m = evaluate_regression(y_test, y_pred)
        rows.append(
            {
                "model": name,
                "model_type": "required_regressor",
                "r2": round(m["r2"], 4),
                "rmse": round(m["rmse"], 2),
                "mae": round(m["mae"], 2),
            }
        )
        fitted_models[name] = pipe

    # 3. Hyperparameter tuning: 5-fold GridSearchCV on Random Forest Regressor (Q81)
    rf_grid = GridSearchCV(
        estimator=Pipeline(
            [
                ("preprocessor", build_preprocessor(num_f, cat_f, scale_numeric=False)),
                ("model", RandomForestRegressor(n_estimators=200, random_state=config.RANDOM_STATE, n_jobs=-1)),
            ]
        ),
        param_grid={
            "model__max_depth": [6, 10, 12, 16, None],
            "model__min_samples_leaf": [2, 5, 10],
        },
        cv=KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE),
        scoring="r2",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    best_rf_reg: Pipeline = rf_grid.best_estimator_
    rf_tuned_m = evaluate_regression(y_test, best_rf_reg.predict(X_test))
    rows.append(
        {
            "model": "Random Forest Regressor (Tuned)",
            "model_type": "tuned_variant",
            "r2": round(rf_tuned_m["r2"], 4),
            "rmse": round(rf_tuned_m["rmse"], 2),
            "mae": round(rf_tuned_m["mae"], 2),
        }
    )
    fitted_models["Random Forest Regressor (Tuned)"] = best_rf_reg

    # Build consolidated comparison table sorted by R2 descending (Q77)
    comparison_df = pd.DataFrame(rows).sort_values("r2", ascending=False).reset_index(drop=True)
    save_dataframe(comparison_df, config.METRICS_DIR / "reg_model_comparison.csv")

    # Select best model (excluding Finance baseline) by R2 descending
    non_baseline = comparison_df[comparison_df["model_type"] != "finance_baseline"]
    best_model_name = str(non_baseline.iloc[0]["model"])
    best_model = fitted_models[best_model_name]
    best_pred = best_model.predict(X_test)
    best_metrics = evaluate_regression(y_test, best_pred)

    # 4. Save models to models/
    save_model(best_model, config.MODELS_DIR / "best_regressor.joblib")
    model_filenames = {
        "Linear Regression": "reg_linear_regression.joblib",
        "Decision Tree Regressor": "reg_decision_tree.joblib",
        "Random Forest Regressor": "reg_random_forest.joblib",
        "KNN Regressor": "reg_knn.joblib",
        "Random Forest Regressor (Tuned)": "reg_random_forest_tuned.joblib",
    }
    for m_name, fname in model_filenames.items():
        save_model(fitted_models[m_name], config.MODELS_DIR / fname)

    # 5. Save test predictions & channel-level breakdown
    preds_df = pd.DataFrame(
        {
            "deal_id": splits["deal_id_test"].values,
            "lead_source": test_lead_source.values,
            "actual_final_deal_revenue": np.round(y_test.to_numpy(), 2),
            "predicted_final_deal_revenue": np.round(best_pred, 2),
            "residual": np.round(y_test.to_numpy() - best_pred, 2),
            "flat_heuristic_prediction": np.round(heuristic_pred, 2),
        }
    )
    save_dataframe(preds_df, config.METRICS_DIR / "reg_test_predictions.csv")

    channel_df = evaluate_regression_by_channel(test_lead_source, y_test, best_pred)
    save_dataframe(channel_df, config.METRICS_DIR / "reg_channel_metrics_best.csv")

    # 6. Feature importances for Random Forest Regressor (Q75)
    rf_pipe = fitted_models["Random Forest Regressor"]
    rf_imp_df = pd.DataFrame(
        {
            "feature": _extract_feature_names(rf_pipe),
            "importance": rf_pipe.named_steps["model"].feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    save_dataframe(rf_imp_df, config.METRICS_DIR / "reg_rf_feature_importance.csv")

    # 7. Supplementary diagnostic: Won-only deals (explicitly NOT primary benchmark)
    df_won = df[df["deal_won"] == "Won"].reset_index(drop=True)
    sp_won = prepare_features(df_won, task="regression", strict_pre_outcome=True, random_state=config.RANDOM_STATE)
    won_rows: list[dict[str, Any]] = []
    for name, pipe in build_regressors(sp_won["numeric_features"], sp_won["categorical_features"]).items():
        pipe.fit(sp_won["X_train"], sp_won["y_train"])
        wm = evaluate_regression(sp_won["y_test"], pipe.predict(sp_won["X_test"]))
        won_rows.append(
            {
                "model": name,
                "r2": round(wm["r2"], 4),
                "rmse": round(wm["rmse"], 2),
                "mae": round(wm["mae"], 2),
            }
        )
    won_df = pd.DataFrame(won_rows).sort_values("r2", ascending=False).reset_index(drop=True)
    save_dataframe(won_df, config.METRICS_DIR / "reg_won_only_diagnostic.csv")

    # 8. Sensitivity checks: strict_pre_outcome=False & log1p deal_amount_quoted
    sp_full = prepare_features(df, task="regression", strict_pre_outcome=False, random_state=config.RANDOM_STATE)
    rf_full = build_regressors(sp_full["numeric_features"], sp_full["categorical_features"])["Random Forest Regressor"]
    rf_full.fit(sp_full["X_train"], sp_full["y_train"])
    rf_full_m = evaluate_regression(sp_full["y_test"], rf_full.predict(sp_full["X_test"]))

    rf_log = _build_log1p_rf_regressor(num_f, cat_f, random_state=config.RANDOM_STATE)
    rf_log.fit(X_train, y_train)
    rf_log_m = evaluate_regression(y_test, rf_log.predict(X_test))

    # 9. Generate graphs
    plot_regression_comparison(comparison_df)
    plot_actual_vs_predicted(y_test.to_numpy(), best_pred, best_model_name)
    plot_residuals(y_test.to_numpy(), best_pred, best_model_name)
    plot_feature_importance_comparison(
        rf_imp_df,
        "Top 15 Features — Random Forest Regressor",
        "importance",
        config.GRAPHS_DIR / "reg_feature_importance.png",
    )
    core_reg_df = comparison_df[comparison_df["model_type"] == "required_regressor"]
    plot_won_only_vs_all(core_reg_df, won_df)

    # Target benchmarks check (honest!)
    target_checks = {
        "r2_target_0.65_met": bool(best_metrics["r2"] >= 0.65),
        "rmse_target_60000_met": bool(best_metrics["rmse"] <= 60000.0),
    }

    summary = {
        "task": "regression",
        "target": config.REGRESSION_TARGET,
        "primary_scope": "all_deals (n=5,500) per brief & Q69 — unconditional expected revenue without leaking deal_won",
        "strict_pre_outcome": True,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_win_rate_used_for_heuristic": round(train_win_rate, 4),
        "finance_flat_win_rate_heuristic": {k: round(v, 4) if k == "r2" else round(v, 2) for k, v in h_metrics.items()},
        "best_overall_model": best_model_name,
        "best_overall_metrics": {k: round(v, 4) if k == "r2" else round(v, 2) for k, v in best_metrics.items()},
        "rf_gridsearch_best_params": rf_grid.best_params_,
        "rf_gridsearch_best_cv_r2": round(float(rf_grid.best_score_), 4),
        "won_only_diagnostic_best": won_df.iloc[0].to_dict(),
        "sensitivity_checks_supplementary": {
            "rf_strict_pre_outcome_false": {k: round(v, 4) if k == "r2" else round(v, 2) for k, v in rf_full_m.items()},
            "rf_log1p_deal_amount_quoted": {k: round(v, 4) if k == "r2" else round(v, 2) for k, v in rf_log_m.items()},
        },
        "target_benchmarks": target_checks,
        "focus_channel_metrics_best_model": channel_df[channel_df["is_focus_channel"]].to_dict(orient="records"),
    }
    save_metrics(summary, config.METRICS_DIR / "reg_summary.json")
    return summary


if __name__ == "__main__":
    out = run_regression_pipeline()
    print(f"REG_DONE | BEST={out['best_overall_model']} | METRICS={out['best_overall_metrics']}")
    print(f"HEURISTIC={out['finance_flat_win_rate_heuristic']}")
    print(f"RF_GRID_BEST={out['rf_gridsearch_best_params']} | CV_R2={out['rf_gridsearch_best_cv_r2']}")
    print(f"WON_ONLY_BEST={out['won_only_diagnostic_best']}")
    print(f"TARGETS={out['target_benchmarks']}")
