"""
model_evaluation.py
--------------------
Evaluates all trained models: Accuracy, Precision, Recall, F1,
Confusion Matrix, ROC Curve, Feature Importance.
Saves evaluation report to reports/ and plots to plots/.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, os, warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

sns.set_theme(style="whitegrid", palette="Set2")
PLOT_DIR   = "plots";   os.makedirs(PLOT_DIR,   exist_ok=True)
REPORT_DIR = "reports"; os.makedirs(REPORT_DIR, exist_ok=True)

MODEL_FILES = {
    "Logistic Regression":    "models/logistic_regression.pkl",
    "Decision Tree":          "models/decision_tree.pkl",
    "Random Forest":          "models/random_forest.pkl",
    "Support Vector Machine": "models/support_vector_machine.pkl",
}


def _save(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [✓] Saved → {path}")


def evaluate_all():
    print("=" * 60)
    print("  MODEL EVALUATION")
    print("=" * 60)

    X_train, X_test, y_train, y_test = joblib.load("models/data_splits.pkl")
    features = joblib.load("models/feature_names.pkl")

    results = []
    roc_data = {}

    for name, path in MODEL_FILES.items():
        if not os.path.exists(path):
            print(f"  [!] Model not found: {path}  – skipping")
            continue

        clf = joblib.load(path)
        y_pred = clf.predict(X_test)

        # Probabilities (for ROC)
        if hasattr(clf, "predict_proba"):
            y_prob = clf.predict_proba(X_test)[:, 1]
        else:
            y_prob = clf.decision_function(X_test)

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)

        results.append({
            "Model":     name,
            "Accuracy":  acc,
            "Precision": prec,
            "Recall":    rec,
            "F1-Score":  f1,
            "ROC-AUC":   roc_auc,
        })
        roc_data[name] = (fpr, tpr, roc_auc)

        print(f"\n{'─'*50}")
        print(f"  {name}")
        print(f"{'─'*50}")
        print(f"  Accuracy  : {acc*100:.2f}%")
        print(f"  Precision : {prec*100:.2f}%")
        print(f"  Recall    : {rec*100:.2f}%")
        print(f"  F1-Score  : {f1*100:.2f}%")
        print(f"  ROC-AUC   : {roc_auc:.4f}")
        print("\n  Classification Report:")
        print(classification_report(y_test, y_pred,
              target_names=["Stay (0)", "Leave (1)"], zero_division=0))

        # --- Per-model Confusion Matrix ---
        cm  = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Predicted Stay", "Predicted Leave"],
                    yticklabels=["Actual Stay",    "Actual Leave"])
        ax.set_title(f"Confusion Matrix – {name}", fontweight="bold")
        safe = name.lower().replace(" ", "_")
        _save(fig, f"cm_{safe}.png")

    # ── Summary Table ─────────────────────────────────────────────────────────
    df_res = pd.DataFrame(results).set_index("Model")
    print("\n" + "=" * 60)
    print("  SUMMARY TABLE")
    print("=" * 60)
    print(df_res.to_string(float_format="{:.4f}".format))

    # Save CSV report with explicit encoding
    out_csv = os.path.join(REPORT_DIR, "model_comparison.csv")
    df_res.reset_index().to_csv(out_csv, index=False, encoding="utf-8")
    print(f"\n[✓] Report saved → {out_csv}")

    # ── All Models – Metrics Bar Chart ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df_res))
    width = 0.18
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    colors  = ["#3498DB", "#E67E22", "#2ECC71", "#9B59B6", "#E74C3C"]
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        ax.bar(x + i * width, df_res[metric], width, label=metric,
               color=color, alpha=0.88, edgecolor="white")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(df_res.index, rotation=12, ha="right")
    ax.set_ylim(0, 1.15); ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison", fontsize=15, fontweight="bold")
    ax.legend(loc="upper right", ncol=5, fontsize=9)
    _save(fig, "model_comparison_bar.png")

    # ── ROC Curves ────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 7))
    for name, (fpr, tpr, roc_auc) in roc_data.items():
        ax.plot(fpr, tpr, linewidth=2.2, label=f"{name} (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Classifier")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="grey")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves – All Models", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right"); ax.grid(True, alpha=0.4)
    _save(fig, "roc_curves_all_models.png")

    # ── Feature Importance (Random Forest) ────────────────────────────────────
    rf = joblib.load("models/random_forest.pkl")
    imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(x=imp.values, y=imp.index, palette="viridis", ax=ax)
    ax.set_title("Top 15 Feature Importances (Random Forest)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score")
    _save(fig, "feature_importance_rf.png")

    print("\n[✓] All evaluation plots saved to plots/")
    print("=" * 60)
    return df_res


if __name__ == "__main__":
    evaluate_all()
