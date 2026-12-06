# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Evaluation metrics, error analysis, subgroup checks and Part B plots."""

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src import config  # noqa: E402


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Compute classification metrics from true labels and predicted probabilities."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "brier_loss": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def subgroup_metrics(test_df: pd.DataFrame, y_true: pd.Series,
                     y_prob: np.ndarray, min_rows: int = 150) -> pd.DataFrame:
    """Evaluate the chosen model across boroughs, top agencies, channels and dates."""
    work = test_df.copy()
    work["y_true"] = np.asarray(y_true)
    work["y_prob"] = np.asarray(y_prob)
    work["created_day"] = pd.to_datetime(work["created_date"]).dt.strftime("%Y-%m-%d")

    rows = []
    for col in ["borough", "agency", "open_data_channel_type", "created_day"]:
        for group_val, part in work.groupby(col, dropna=False):
            if len(part) < min_rows or part["y_true"].nunique() < 2:
                continue
            m = compute_metrics(part["y_true"], part["y_prob"])
            rows.append({
                "dimension": col,
                "subgroup": str(group_val),
                "n_rows": int(len(part)),
                "actual_24h_rate": round(float(part["y_true"].mean()), 3),
                "pred_mean_prob": round(float(part["y_prob"].mean()), 3),
                "roc_auc": m["roc_auc"],
                "f1": m["f1"],
                "precision": m["precision"],
                "recall": m["recall"],
            })
    return pd.DataFrame(rows).sort_values(["dimension", "n_rows"], ascending=[True, False])


def error_examples(test_df: pd.DataFrame, y_true: pd.Series,
                   y_prob: np.ndarray, n_each: int = 8) -> pd.DataFrame:
    """Return the highest-confidence false positives and false negatives."""
    cols = [
        "unique_key", "created_date", "agency", "complaint_type", "descriptor",
        "borough", "open_data_channel_type", "resolution_hours", "status",
    ]
    present = [c for c in cols if c in test_df.columns]
    work = test_df[present].copy()
    if "resolution_hours" in work.columns:
        work["resolution_hours"] = pd.to_numeric(work["resolution_hours"], errors="coerce").round(2)
    work["actual_closed_24h"] = np.asarray(y_true)
    work["pred_prob_24h"] = np.round(y_prob, 4)
    work["pred_closed_24h"] = (np.asarray(y_prob) >= 0.5).astype(int)

    fp = (
        work[(work["actual_closed_24h"] == 0) & (work["pred_closed_24h"] == 1)]
        .sort_values("pred_prob_24h", ascending=False)
        .head(n_each)
        .assign(error_type="False Positive (predicted <=24h, actually >24h)")
    )
    fn = (
        work[(work["actual_closed_24h"] == 1) & (work["pred_closed_24h"] == 0)]
        .sort_values("pred_prob_24h", ascending=True)
        .head(n_each)
        .assign(error_type="False Negative (predicted >24h, actually <=24h)")
    )
    return pd.concat([fp, fn], ignore_index=True)


def compute_feature_importance(pipeline, X_test: pd.DataFrame, y_test: pd.Series,
                               max_samples: int = 5000) -> pd.DataFrame:
    """Compute permutation importance on input columns using ROC-AUC drop."""
    if len(X_test) > max_samples:
        rng = np.random.default_rng(config.RANDOM_STATE)
        idx = rng.choice(len(X_test), size=max_samples, replace=False)
        X_sub, y_sub = X_test.iloc[idx], y_test.iloc[idx]
    else:
        X_sub, y_sub = X_test, y_test

    perm = permutation_importance(
        pipeline, X_sub, y_sub,
        scoring="roc_auc",
        n_repeats=5,
        random_state=config.RANDOM_STATE,
        n_jobs=1,
    )
    return (
        pd.DataFrame({
            "feature": list(X_sub.columns),
            "roc_auc_drop_mean": np.round(perm.importances_mean, 5),
            "roc_auc_drop_std": np.round(perm.importances_std, 5),
        })
        .sort_values("roc_auc_drop_mean", ascending=False)
        .reset_index(drop=True)
    )


def plot_roc_and_pr_curves(y_true, model_probs: dict, out_dir=config.FIG_DIR):
    """Save side-by-side ROC and Precision-Recall curves for all models."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc_val = roc_auc_score(y_true, probs)
        ax1.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap_val = average_precision_score(y_true, probs)
        ax2.plot(rec, prec, linewidth=2, label=f"{name} (PR-AUC={ap_val:.3f})")

    ax1.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (0.500)")
    ax1.set_title("ROC curves on held-out future test days")
    ax1.set_xlabel("False Positive Rate (1 - specificity)")
    ax1.set_ylabel("True Positive Rate (recall)")
    ax1.legend(loc="lower right", fontsize=8.5)

    base_rate = float(np.mean(y_true))
    ax2.axhline(base_rate, color="k", linestyle="--", linewidth=1,
                label=f"Positive rate ({base_rate:.3f})")
    ax2.set_title("Precision-Recall curves on held-out future test days")
    ax2.set_xlabel("Recall (share of <=24h requests caught)")
    ax2.set_ylabel("Precision (share of <=24h predictions correct)")
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    path = out_dir / "fig6_model_roc_pr_curves.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_confusion_matrix(y_true, y_prob, model_name: str, out_dir=config.FIG_DIR):
    """Save an annotated 2x2 confusion matrix for the selected model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y_pred = (np.asarray(y_prob) >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Slow / Open (>24h)", "Fast (<=24h)"]

    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted class (threshold = 0.50)")
    ax.set_ylabel("Actual class")
    ax.set_title(f"Test-set confusion matrix ({model_name}, n={len(y_true):,})")

    total = cm.sum()
    for i in range(2):
        for j in range(2):
            pct = 100.0 * cm[i, j] / total
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]:,}\n({pct:.1f}%)",
                    ha="center", va="center", color=color, fontweight="bold")

    fig.tight_layout()
    path = out_dir / "fig7_confusion_matrix_best_model.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_permutation_importance(imp_df: pd.DataFrame, out_dir=config.FIG_DIR):
    """Horizontal bar chart of input-column permutation importance."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = imp_df.sort_values("roc_auc_drop_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(ordered["feature"], ordered["roc_auc_drop_mean"],
            xerr=ordered["roc_auc_drop_std"], color="#4c72b0", capsize=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Permutation feature importance on held-out test set")
    ax.set_xlabel("Mean drop in ROC-AUC when feature is shuffled (5 repeats)")
    ax.set_ylabel("Input feature")
    fig.tight_layout()
    path = out_dir / "fig8_permutation_importance.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
