"""
03_evaluation.py
Intelligent Adaptive Study Planner - Phase 3: Model Evaluation
Metrics: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # non-interactive backend for scripts
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve, auc,
)
from sklearn.preprocessing import label_binarize

# ─────────────────────────────────────────────
# 1. HELPERS
# ─────────────────────────────────────────────

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


# ─────────────────────────────────────────────
# 2. CORE METRICS
# ─────────────────────────────────────────────

def compute_metrics(model, X_test, y_test, model_name: str = "") -> dict:
    y_pred = model.predict(X_test)

    metrics = {
        "Model":     model_name,
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "F1-Score":  round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
    }

    # ROC-AUC (one-vs-rest for multiclass)
    try:
        classes  = np.unique(y_test)
        y_bin    = label_binarize(y_test, classes=classes)
        y_prob   = model.predict_proba(X_test)
        roc_auc  = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="weighted")
        metrics["ROC-AUC"] = round(roc_auc, 4)
    except Exception:
        metrics["ROC-AUC"] = "N/A"

    return metrics


def evaluate_all(trained_models: dict, X_test, y_test) -> pd.DataFrame:
    rows = [compute_metrics(m, X_test, y_test, name) for name, m in trained_models.items()]
    df = pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    print("\n" + "=" * 65)
    print("EVALUATION RESULTS")
    print("=" * 65)
    print(df.to_string(index=False))
    return df


# ─────────────────────────────────────────────
# 3. CONFUSION MATRIX PLOT
# ─────────────────────────────────────────────

def plot_confusion_matrix(
    model, X_test, y_test,
    model_name: str,
    class_names: list,
    save_dir: str = "../data/plots",
) -> None:
    y_pred = model.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()

    path = os.path.join(ensure_dir(save_dir), f"cm_{model_name.replace(' ', '_').lower()}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  ✔ Confusion matrix saved → {path}")


# ─────────────────────────────────────────────
# 4. ROC CURVE PLOT
# ─────────────────────────────────────────────

def plot_roc_curves(
    trained_models: dict,
    X_test, y_test,
    save_dir: str = "../data/plots",
) -> None:
    classes = np.unique(y_test)
    n_cls   = len(classes)
    y_bin   = label_binarize(y_test, classes=classes)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors  = plt.cm.tab10(np.linspace(0, 1, len(trained_models)))

    for (name, model), color in zip(trained_models.items(), colors):
        try:
            y_prob  = model.predict_proba(X_test)
            fpr_all, tpr_all = [], []
            for i in range(n_cls):
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
                fpr_all.append(fpr)
                tpr_all.append(tpr)
            # Macro average
            all_fpr = np.unique(np.concatenate(fpr_all))
            mean_tpr = np.zeros_like(all_fpr)
            for i in range(n_cls):
                mean_tpr += np.interp(all_fpr, fpr_all[i], tpr_all[i])
            mean_tpr /= n_cls
            roc_auc_val = auc(all_fpr, mean_tpr)
            ax.plot(all_fpr, mean_tpr, color=color, lw=2,
                    label=f"{name} (AUC = {roc_auc_val:.3f})")
        except Exception as e:
            print(f"  [WARN] ROC skipped for {name}: {e}")

    ax.plot([0, 1], [0, 1], "k--", lw=1.5)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (Macro Average) — All Models", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()

    path = os.path.join(ensure_dir(save_dir), "roc_curves_all.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  ✔ ROC curves saved → {path}")


# ─────────────────────────────────────────────
# 5. BAR CHART: METRIC COMPARISON
# ─────────────────────────────────────────────

def plot_metric_comparison(results_df: pd.DataFrame, save_dir: str = "../data/plots") -> None:
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    df_plot = results_df[["Model"] + metrics].set_index("Model")

    fig, ax = plt.subplots(figsize=(10, 5))
    df_plot.plot(kind="bar", ax=ax, colormap="viridis", width=0.7)
    ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1)
    ax.set_xticklabels(df_plot.index, rotation=30, ha="right")
    ax.legend(loc="lower right")
    plt.tight_layout()

    path = os.path.join(ensure_dir(save_dir), "metric_comparison.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  ✔ Metric comparison chart saved → {path}")


# ─────────────────────────────────────────────
# 6. CLASSIFICATION REPORT
# ─────────────────────────────────────────────

def print_classification_report(model, X_test, y_test, class_names, model_name: str) -> None:
    y_pred = model.predict(X_test)
    print(f"\n── Classification Report: {model_name} ──")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from _02_ml_models import load_data, load_models          # noqa: E402

    X_train, X_test, y_train, y_test = load_data()
    trained_models = load_models()

    if not trained_models:
        print("[ERROR] No trained models found. Run 02_ml_models.py first.")
        raise SystemExit(1)

    class_names = ["Average", "Excellent", "Good", "Poor"]   # alphabetical order from LabelEncoder

    # ── Full evaluation table
    results_df = evaluate_all(trained_models, X_test, y_test)

    # ── Per-model: confusion matrix + classification report
    print("\n[INFO] Generating plots …")
    for name, model in trained_models.items():
        plot_confusion_matrix(model, X_test, y_test, name, class_names)
        print_classification_report(model, X_test, y_test, class_names, name)

    # ── ROC curves (all models on one chart)
    plot_roc_curves(trained_models, X_test, y_test)

    # ── Metric comparison bar chart
    plot_metric_comparison(results_df)

    print("\n[DONE] Evaluation complete. Plots saved to ../data/plots/")