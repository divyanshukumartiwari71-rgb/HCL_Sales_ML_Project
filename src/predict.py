"""Inference utilities for loading saved model Pipelines and predicting.

Loads ``models/best_classifier.joblib`` and ``models/best_regressor.joblib``,
verifies predictions on held-out sample records (including Partner and Event
deals), and exports sample verification predictions to
``outputs/metrics/sample_predictions_test.csv``.

Run directly:

    python -m src.predict
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config
from src.preprocessing import prepare_features


def load_model(model_path: Path) -> Any:
    """Load a serialized sklearn Pipeline artifact from disk."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    return joblib.load(model_path)


def generate_predictions(model: Any, input_data: pd.DataFrame) -> Any:
    """Generate predictions using a loaded Pipeline on prepared input features."""
    return model.predict(input_data)


def run_sample_inference_test(n_per_channel: int = 2) -> pd.DataFrame:
    """Reload saved best models and run sample inference on held-out test rows."""
    clf_path = config.MODELS_DIR / "best_classifier.joblib"
    reg_path = config.MODELS_DIR / "best_regressor.joblib"

    clf_model = load_model(clf_path)
    reg_model = load_model(reg_path)

    df = pd.read_csv(config.CLEANED_DATA_FILE)
    clf_splits = prepare_features(df, task="classification", strict_pre_outcome=True, random_state=config.RANDOM_STATE)
    reg_splits = prepare_features(df, task="regression", strict_pre_outcome=True, random_state=config.RANDOM_STATE)

    # Pick sample rows held out by BOTH classification and regression splits
    common_test_idx = clf_splits["X_test"].index.intersection(reg_splits["X_test"].index)
    test_meta = df.loc[
        common_test_idx,
        ["deal_id", "lead_source", "industry", "deal_amount_quoted", "deal_won", "final_deal_revenue"],
    ].copy()
    sample_indices = (
        test_meta.groupby("lead_source", sort=True)
        .head(n_per_channel)
        .index
    )

    X_sample = clf_splits["X_test"].loc[sample_indices]
    clf_pred = clf_model.predict(X_sample)
    clf_prob = clf_model.predict_proba(X_sample)[:, 1]
    reg_pred = reg_model.predict(X_sample)

    # Sanity-check single-row inference as well
    one_row_prob = float(clf_model.predict_proba(X_sample.iloc[[0]])[:, 1][0])
    one_row_rev = float(reg_model.predict(X_sample.iloc[[0]])[0])
    assert np.isfinite(one_row_prob) and 0.0 <= one_row_prob <= 1.0
    assert np.isfinite(one_row_rev)

    out_df = pd.DataFrame(
        {
            "deal_id": test_meta.loc[sample_indices, "deal_id"].values,
            "lead_source": test_meta.loc[sample_indices, "lead_source"].values,
            "industry": test_meta.loc[sample_indices, "industry"].values,
            "deal_amount_quoted": test_meta.loc[sample_indices, "deal_amount_quoted"].values,
            "actual_deal_won": test_meta.loc[sample_indices, "deal_won"].values,
            "pred_deal_won": ["Won" if p == 1 else "Lost" for p in clf_pred],
            "pred_prob_won": np.round(clf_prob, 4),
            "actual_final_deal_revenue": np.round(test_meta.loc[sample_indices, "final_deal_revenue"].values, 2),
            "pred_final_deal_revenue": np.round(reg_pred, 2),
        }
    )

    # Verify regressor test split loaded cleanly too
    reg_check = reg_model.predict(reg_splits["X_test"].iloc[:3])
    assert len(reg_check) == 3 and np.all(np.isfinite(reg_check))

    out_path = config.METRICS_DIR / "sample_predictions_test.csv"
    out_df.to_csv(out_path, index=False)
    return out_df


if __name__ == "__main__":
    preds = run_sample_inference_test(n_per_channel=2)
    print("INFERENCE_TEST_OK")
    print(preds.to_string(index=False))
