"""Model evaluation, metric reporting, and visualization utilities.

Computes classification and regression metrics, evaluates channel-level
performance (especially Partner and Event lead sources), persists structured
metric outputs to ``outputs/metrics/``, and writes diagnostic plots to
``outputs/graphs/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reproducible file output
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)

import config

# Clean consistent plotting style
sns.set_theme(style="whitegrid", context="notebook")
PALETTE = sns.color_palette("Set2")


def evaluate_classification(
    y_true: Any,
    y_pred: Any,
    y_prob: Any = None,
) -> dict[str, Any]:
    """Compute core classification metrics and confusion matrix counts."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    if y_prob is not None and len(np.unique(y_true_arr)) == 2:
        y_prob_arr = np.asarray(y_prob)
        metrics["roc_auc"] = float(roc_auc_score(y_true_arr, y_prob_arr))
        metrics["pr_auc"] = float(average_precision_score(y_true_arr, y_prob_arr))
    return metrics


def evaluate_regression(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Compute core regression metrics: R2, RMSE, and MAE."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return {
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
        "rmse": float(root_mean_squared_error(y_true_arr, y_pred_arr)),
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
    }


def evaluate_classification_by_channel(
    lead_sources: pd.Series,
    y_true: Any,
    y_pred: Any,
    y_prob: Any,
) -> pd.DataFrame:
    """Compute classification metrics sliced by ``lead_source`` channel."""
    rows: list[dict[str, Any]] = []
    frame = pd.DataFrame(
        {
            "lead_source": lead_sources.values,
            "y_true": np.asarray(y_true),
            "y_pred": np.asarray(y_pred),
            "y_prob": np.asarray(y_prob),
        }
    )
    for channel, grp in frame.groupby("lead_source", sort=True):
        m = evaluate_classification(grp["y_true"], grp["y_pred"], grp["y_prob"])
        rows.append(
            {
                "lead_source": str(channel),
                "n_test": int(len(grp)),
                "won_count": int(grp["y_true"].sum()),
                "win_rate_pct": round(float(grp["y_true"].mean() * 100.0), 2),
                "accuracy": round(m["accuracy"], 4),
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1": round(m["f1"], 4),
                "roc_auc": round(m["roc_auc"], 4) if not np.isnan(m["roc_auc"]) else None,
                "pr_auc": round(m["pr_auc"], 4) if not np.isnan(m["pr_auc"]) else None,
                "is_focus_channel": str(channel) in ("Partner", "Event"),
            }
        )
    return pd.DataFrame(rows)


def evaluate_regression_by_channel(
    lead_sources: pd.Series,
    y_true: Any,
    y_pred: Any,
) -> pd.DataFrame:
    """Compute regression metrics sliced by ``lead_source`` channel."""
    rows: list[dict[str, Any]] = []
    frame = pd.DataFrame(
        {
            "lead_source": lead_sources.values,
            "y_true": np.asarray(y_true, dtype=float),
            "y_pred": np.asarray(y_pred, dtype=float),
        }
    )
    for channel, grp in frame.groupby("lead_source", sort=True):
        m = evaluate_regression(grp["y_true"], grp["y_pred"])
        rows.append(
            {
                "lead_source": str(channel),
                "n_test": int(len(grp)),
                "mean_actual": round(float(grp["y_true"].mean()), 2),
                "mean_predicted": round(float(grp["y_pred"].mean()), 2),
                "r2": round(m["r2"], 4),
                "rmse": round(m["rmse"], 2),
                "mae": round(m["mae"], 2),
                "is_focus_channel": str(channel) in ("Partner", "Event"),
            }
        )
    return pd.DataFrame(rows)


def save_metrics(metrics: dict[str, Any], output_path: Path) -> None:
    """Save computed evaluation metrics as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def save_dataframe(df: pd.DataFrame, output_path: Path) -> None:
    """Save tabular evaluation results to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def save_plot(figure: plt.Figure, output_path: Path) -> None:
    """Save a matplotlib figure cleanly and close it to free memory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------------------
# Classification plots
# ---------------------------------------------------------------------------

def plot_classification_comparison(comparison_df: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Bar chart comparing Accuracy, F1, and ROC-AUC against target benchmarks."""
    dest = output_path or (config.GRAPHS_DIR / "clf_model_comparison.png")
    df_plot = comparison_df[comparison_df["model_type"] == "required_classifier"].copy()
    melted = df_plot.melt(
        id_vars="model",
        value_vars=["accuracy", "f1", "roc_auc"],
        var_name="metric",
        value_name="score",
    )
    metric_labels = {"accuracy": "Accuracy", "f1": "F1-Score", "roc_auc": "ROC-AUC"}
    melted["metric"] = melted["metric"].map(metric_labels)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=melted, x="model", y="score", hue="metric", ax=ax, palette="Set2")
    ax.axhline(0.80, color="#c0392b", linestyle="--", linewidth=1.2, label="Target Accuracy (0.80)")
    ax.axhline(0.76, color="#2980b9", linestyle=":", linewidth=1.2, label="Target ROC-AUC (0.76)")
    ax.axhline(0.75, color="#27ae60", linestyle="-.", linewidth=1.2, label="Target F1 (0.75)")
    ax.set_ylim(0, 1.0)
    ax.set_title("Classification Model Comparison vs. Project Target Benchmarks")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    save_plot(fig, dest)
    return dest


def plot_roc_curves(roc_payload: dict[str, tuple[np.ndarray, np.ndarray, float]], output_path: Path | None = None) -> Path:
    """Overlay ROC curves for all evaluated classifiers."""
    dest = output_path or (config.GRAPHS_DIR / "clf_roc_curves.png")
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, (y_true, y_prob, auc_val) in roc_payload.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.0, label="Random Chance (0.5000)")
    ax.set_title("ROC Curves — Classification Models (Held-Out Test Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8)
    save_plot(fig, dest)
    return dest


def plot_pr_curve(y_true: np.ndarray, y_prob: np.ndarray, model_name: str, output_path: Path | None = None) -> Path:
    """Plot Precision-Recall curve for the selected best classifier."""
    dest = output_path or (config.GRAPHS_DIR / "clf_pr_curve_best.png")
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    baseline = float(np.mean(y_true))

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.plot(rec, prec, color="#2980b9", linewidth=2.0, label=f"{model_name} (AP = {ap:.4f})")
    ax.axhline(baseline, color="gray", linestyle="--", linewidth=1.2, label=f"Positive Rate Baseline ({baseline:.4f})")
    ax.set_title(f"Precision-Recall Curve — {model_name}")
    ax.set_xlabel("Recall (Won)")
    ax.set_ylabel("Precision (Won)")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left")
    save_plot(fig, dest)
    return dest


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_name: str, output_path: Path | None = None) -> Path:
    """Plot annotated confusion matrix heatmap."""
    dest = output_path or (config.GRAPHS_DIR / "clf_confusion_matrix_best.png")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Lost (0)", "Predicted Won (1)"],
        yticklabels=["Actual Lost (0)", "Actual Won (1)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}")
    ax.set_ylabel("Actual Class")
    ax.set_xlabel("Predicted Class")
    save_plot(fig, dest)
    return dest


def plot_channel_performance(channel_df: pd.DataFrame, model_name: str, output_path: Path | None = None) -> Path:
    """Plot F1 and ROC-AUC by lead_source highlighting Partner and Event."""
    dest = output_path or (config.GRAPHS_DIR / "clf_channel_performance.png")
    melted = channel_df.melt(
        id_vars=["lead_source", "is_focus_channel"],
        value_vars=["accuracy", "f1", "roc_auc"],
        var_name="metric",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.barplot(data=melted, x="lead_source", y="score", hue="metric", ax=ax, palette="Set2")
    ax.set_title(f"Channel-Level Performance ({model_name}) — Partner & Event Highlighted")
    ax.set_xlabel("Lead Source (Partner & Event are focus channels)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    for tick in ax.get_xticklabels():
        if tick.get_text() in ("Partner", "Event"):
            tick.set_fontweight("bold")
            tick.set_color("#c0392b")
    ax.legend(title="Metric", loc="upper right")
    save_plot(fig, dest)
    return dest


def plot_threshold_sweep(sweep_df: pd.DataFrame, model_name: str, output_path: Path | None = None) -> Path:
    """Plot Precision, Recall, F1, and Accuracy across decision thresholds."""
    dest = output_path or (config.GRAPHS_DIR / "clf_threshold_sweep.png")
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for col, label in [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-Score"),
        ("accuracy", "Accuracy"),
    ]:
        ax.plot(sweep_df["threshold"], sweep_df[col], marker="o", linewidth=1.8, label=label)
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1.0, label="Default Threshold (0.5)")
    ax.set_title(f"Decision Threshold Sweep — {model_name}")
    ax.set_xlabel("Decision Threshold (predict Won if P >= t)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="best")
    save_plot(fig, dest)
    return dest


def plot_feature_importance_comparison(
    importance_df: pd.DataFrame,
    title: str,
    value_col: str,
    output_path: Path,
    top_n: int = 15,
) -> Path:
    """Horizontal bar chart for top feature importances."""
    top = importance_df.sort_values(value_col, ascending=False).head(top_n).sort_values(value_col, ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top[value_col], color="#3b82f6")
    ax.set_title(title)
    ax.set_xlabel(value_col.replace("_", " ").title())
    ax.set_ylabel("Feature")
    save_plot(fig, output_path)
    return output_path


def plot_knn_elbow(elbow_df: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Plot KNN accuracy and F1 across odd values of k."""
    dest = output_path or (config.GRAPHS_DIR / "clf_knn_elbow.png")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(elbow_df["k"], elbow_df["accuracy"], marker="o", label="Test Accuracy")
    ax.plot(elbow_df["k"], elbow_df["f1"], marker="s", label="Test F1-Score")
    ax.set_xticks(elbow_df["k"])
    ax.set_title("KNN Classifier — Performance vs. k (Scaled Features)")
    ax.set_xlabel("Number of Neighbors (k)")
    ax.set_ylabel("Score")
    ax.legend()
    save_plot(fig, dest)
    return dest


# ---------------------------------------------------------------------------
# Regression plots
# ---------------------------------------------------------------------------

def plot_regression_comparison(comparison_df: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Side-by-side R2 and RMSE comparison across regression models & baseline."""
    dest = output_path or (config.GRAPHS_DIR / "reg_model_comparison.png")
    df_plot = comparison_df.copy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=df_plot, x="model", y="r2", ax=axes[0], color="#3b82f6")
    axes[0].axhline(0.65, color="#c0392b", linestyle="--", linewidth=1.2, label="Target R² (0.65)")
    axes[0].set_title("Regression R² vs. Target Benchmark")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("R²")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend()

    sns.barplot(data=df_plot, x="model", y="rmse", ax=axes[1], color="#10b981")
    axes[1].axhline(60000, color="#c0392b", linestyle="--", linewidth=1.2, label="Target RMSE (60,000)")
    axes[1].set_title("Regression RMSE vs. Target Benchmark")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("RMSE (currency units)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend()

    save_plot(fig, dest)
    return dest


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_path: Path | None = None,
) -> Path:
    """Scatterplot of actual vs. predicted revenue with 45-degree line."""
    dest = output_path or (config.GRAPHS_DIR / "reg_actual_vs_predicted_best.png")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(y_true, y_pred, alpha=0.35, s=18, color="#2563eb", edgecolors="none")
    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot([lo, hi], [lo, hi], color="#c0392b", linestyle="--", linewidth=1.5, label="Ideal (y = ŷ)")
    ax.set_title(f"Actual vs. Predicted Revenue — {model_name}")
    ax.set_xlabel("Actual final_deal_revenue")
    ax.set_ylabel("Predicted final_deal_revenue")
    ax.legend()
    save_plot(fig, dest)
    return dest


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_path: Path | None = None,
) -> Path:
    """Plot residuals (actual - predicted) vs. predicted values."""
    dest = output_path or (config.GRAPHS_DIR / "reg_residuals_best.png")
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.scatter(y_pred, residuals, alpha=0.35, s=18, color="#7c3aed", edgecolors="none")
    ax.axhline(0, color="#c0392b", linestyle="--", linewidth=1.4)
    ax.set_title(f"Residuals vs. Predicted Revenue — {model_name}")
    ax.set_xlabel("Predicted final_deal_revenue")
    ax.set_ylabel("Residual (Actual − Predicted)")
    save_plot(fig, dest)
    return dest


def plot_won_only_vs_all(all_df: pd.DataFrame, won_df: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Compare R2 on all deals vs. supplementary Won-only diagnostic."""
    dest = output_path or (config.GRAPHS_DIR / "reg_won_only_comparison.png")
    a = all_df[["model", "r2"]].assign(scope="All Deals (Primary)")
    w = won_df[["model", "r2"]].assign(scope="Won-Only (Diagnostic)")
    combined = pd.concat([a, w], ignore_index=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=combined, x="model", y="r2", hue="scope", ax=ax, palette="Set2")
    ax.axhline(0.65, color="#c0392b", linestyle="--", linewidth=1.2, label="Target R² (0.65)")
    ax.set_title("Regression R² — All Deals (Primary) vs. Won-Only (Supplementary Diagnostic)")
    ax.set_xlabel("Model")
    ax.set_ylabel("R²")
    ax.tick_params(axis="x", rotation=15)
    ax.legend()
    save_plot(fig, dest)
    return dest
