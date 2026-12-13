"""Metrics, confusion matrix, curves, predictions, error analysis (all per model folder)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)


def evaluate_predictions(y_true, y_pred, model_name, run_dir, training_seconds=None):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    metrics = {
        "model": model_name, "accuracy": accuracy_score(y_true, y_pred),
        "precision_negative": p[0], "recall_negative": r[0], "f1_negative": f[0],
        "precision_positive": p[1], "recall_positive": r[1], "f1_positive": f[1],
        "macro_precision": macro[0], "macro_recall": macro[1], "macro_f1": macro[2],
        "training_seconds": training_seconds,
    }
    pd.DataFrame([metrics]).to_csv(run_dir / "metrics.csv", index=False)
    (run_dir / "classification_report.txt").write_text(
        classification_report(y_true, y_pred, target_names=["negative", "positive"],
                              digits=4, zero_division=0), encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(5.5, 4.5))
    plt.imshow(cm)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.xticks([0, 1], ["Negative", "Positive"]); plt.yticks([0, 1], ["Negative", "Positive"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout(); plt.savefig(run_dir / "confusion_matrix.png", dpi=180); plt.close()
    return metrics


def save_predictions(texts, y_true, y_pred, y_prob, run_dir):
    pd.DataFrame({"text": texts, "true_label": y_true, "predicted_label": y_pred,
                  "probability_positive": y_prob}).to_csv(
        run_dir / "predictions.csv", index=False, encoding="utf-8-sig")


def save_error_analysis(run_dir, limit=100):
    """First `limit` misclassified test tweets, tagged false_positive / false_negative."""
    p = pd.read_csv(run_dir / "predictions.csv")
    p["error_type"] = np.where((p.true_label == 0) & (p.predicted_label == 1), "false_positive",
                      np.where((p.true_label == 1) & (p.predicted_label == 0), "false_negative",
                               "correct"))
    p[p.error_type != "correct"].head(limit).to_csv(
        run_dir / "error_analysis.csv", index=False, encoding="utf-8-sig")


def plot_history(history_df, model_name, run_dir):
    """Training vs validation loss / accuracy curves from history.csv."""
    for metric, title in [("loss", "Loss"), ("accuracy", "Accuracy")]:
        if metric not in history_df or f"val_{metric}" not in history_df:
            continue
        plt.figure(figsize=(7, 5))
        plt.plot(history_df[metric], label="train")
        plt.plot(history_df[f"val_{metric}"], label="validation")
        plt.title(f"{title} - {model_name}"); plt.xlabel("Epoch"); plt.ylabel(title); plt.legend()
        plt.tight_layout(); plt.savefig(run_dir / f"{metric}_curve.png", dpi=180); plt.close()
