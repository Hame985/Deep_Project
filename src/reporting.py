"""Builds outputs/04_comparison/: model table, chart, paper-vs-ours table, FINAL_REPORT.md.
Everything is rebuilt by scanning the per-model folders, so it also works after partial re-runs."""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import BASELINE_DIR, PAPER_DIR

# Numbers reported in the paper (see docs/PAPER_METHODOLOGY.md). overfit = train_acc - test_acc.
PAPER_RESULTS = [
    # dataset, model, train_acc, test_acc, overfit, f1_negative, f1_positive
    ("LABR", "BiLSTM ND",      np.nan, 0.88,   np.nan, 0.58, 0.93),
    ("LABR", "CNN-BiLSTM ND",  np.nan, 0.88,   0.11,   0.56, 0.93),
    ("HTL",  "BiLSTM ND",      0.9972, 0.9364, 0.0608, np.nan, np.nan),
    ("HTL",  "CNN-BiLSTM ND",  0.9985, 0.9478, 0.0507, np.nan, np.nan),
    ("HTL",  "CNN-BiLSTM N",   np.nan, 0.9365, np.nan, np.nan, np.nan),
    ("HTL",  "CNN-BiLSTM D",   np.nan, 0.9202, np.nan, np.nan, np.nan),
]
PAPER_NAME = {"bilstm_ND": "BiLSTM ND", "cnn_bilstm_ND": "CNN-BiLSTM ND",
              "cnn_bilstm_N": "CNN-BiLSTM N", "cnn_bilstm_D": "CNN-BiLSTM D"}


def _md_table(df: pd.DataFrame, floatfmt="{:.4f}") -> str:
    def fmt(v):
        if isinstance(v, float):
            return "-" if np.isnan(v) else floatfmt.format(v)
        return str(v)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(fmt(v) for v in row) + " |"
                            for row in df.itertuples(index=False))


def collect_results(cfg) -> pd.DataFrame:
    rows = []
    for group, kind in [(BASELINE_DIR, "baseline"), (PAPER_DIR, "paper model")]:
        for mfile in sorted((cfg.output_dir / group).glob("*/metrics.csv")):
            m = pd.read_csv(mfile).iloc[0].to_dict()
            m["type"] = kind
            hfile = mfile.parent / "history.csv"
            if hfile.exists():
                h = pd.read_csv(hfile)
                m["best_epoch"] = int(h["val_loss"].idxmin()) + 1      # checkpoint used for the test set
                m["train_accuracy"] = float(h["accuracy"].iloc[-1])    # after the last epoch
                m["val_accuracy"] = float(h["val_accuracy"].iloc[-1])
                m["overfit_gap"] = m["train_accuracy"] - m["val_accuracy"]
            rows.append(m)
    df = pd.DataFrame(rows)
    cols = ["type", "model", "accuracy", "macro_precision", "macro_recall", "macro_f1",
            "precision_negative", "recall_negative", "f1_negative",
            "precision_positive", "recall_positive", "f1_positive",
            "train_accuracy", "val_accuracy", "overfit_gap", "best_epoch", "training_seconds"]
    return df.reindex(columns=cols)


def plot_comparison(df, path):
    d = df.set_index("model")
    ax = d[["accuracy", "macro_f1"]].plot(kind="bar", figsize=(10, 5.5), width=0.75)
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("Score (test set)")
    ax.set_title("Model comparison on the test set"); plt.xticks(rotation=35, ha="right")
    plt.tight_layout(); plt.savefig(path, dpi=180); plt.close()


def paper_vs_ours(df) -> pd.DataFrame:
    rows = [{"source": "Paper", "dataset": d, "model": m, "train_accuracy": tr, "test_accuracy": te,
             "overfit_gap": ov, "f1_negative": fn, "f1_positive": fp}
            for d, m, tr, te, ov, fn, fp in PAPER_RESULTS]
    for r in df[df.type == "paper model"].itertuples(index=False):
        rows.append({"source": "Ours", "dataset": "Arabic tweets (binary)", "model": r.model,
                     "train_accuracy": r.train_accuracy, "test_accuracy": r.accuracy,
                     "overfit_gap": r.overfit_gap, "f1_negative": r.f1_negative,
                     "f1_positive": r.f1_positive})
    return pd.DataFrame(rows)


def build_reports(cfg):
    out = cfg.output_dir / "04_comparison"
    out.mkdir(parents=True, exist_ok=True)
    df = collect_results(cfg)
    if df.empty:
        return df
    df.to_csv(out / "model_comparison.csv", index=False)
    plot_comparison(df, out / "model_comparison.png")
    pvo = paper_vs_ours(df)
    pvo.to_csv(out / "paper_vs_ours.csv", index=False)

    run_info = {}
    if (cfg.output_dir / "run_configuration.json").exists():
        run_info = json.loads((cfg.output_dir / "run_configuration.json").read_text(encoding="utf-8"))
    eda = pd.read_csv(cfg.output_dir / "01_eda" / "eda_statistics.csv").iloc[0] \
        if (cfg.output_dir / "01_eda" / "eda_statistics.csv").exists() else None
    split = run_info.get("split_sizes", {})

    paper = df[df.type == "paper model"].sort_values("macro_f1", ascending=False)
    base = df[df.type == "baseline"].set_index("model")
    lines = ["# Final Report", ""]
    lines += ["## 1. Dataset and split", ""]
    if eda is not None:
        lines += [f"- Samples after filtering to positive/negative and removing duplicates: **{int(eda.n_samples)}** "
                  f"(positive {int(eda.positive)}, negative {int(eda.negative)}).",
                  "- Mixed/neutral tweets are excluded (binary task)."]
    if split:
        lines += [f"- Stratified split, seed {run_info.get('seed')}: train **{split['train']}** / "
                  f"validation **{split['validation']}** / test **{split['test']}**."]
    lines += ["- Models are tuned on validation only (checkpoint = lowest validation loss); "
              "the test set is used once for the numbers below.", ""]
    lines += ["## 2. Results on the test set", "",
              _md_table(df[["model", "accuracy", "macro_precision", "macro_recall", "macro_f1",
                            "f1_negative", "f1_positive", "overfit_gap"]]), "",
              "Test metrics come from the checkpoint with the lowest validation loss (`best_epoch`). `train_accuracy` and "
              "`val_accuracy` are taken after the last epoch, and `overfit_gap` = train - validation accuracy at that epoch "
              "(the paper reports train - test; we use validation so the test set stays untouched during training).", ""]
    lines += ["## 3. Comparison with the paper", "",
              _md_table(pvo[["source", "dataset", "model", "train_accuracy", "test_accuracy",
                             "overfit_gap", "f1_negative", "f1_positive"]]), "",
              "The paper uses LABR and HTL (Arabic **reviews**); we use Arabic **tweets**, so this is a cross-dataset "
              "comparison, not a replication. The paper also uses an 80/20 split; we use 70/15/15 because the project "
              "rules require a validation set.", ""]
    lines += ["## 4. Findings", ""]
    if not paper.empty:
        b = paper.iloc[0]
        lines.append(f"- Best paper-model on test macro-F1: **{b.model}** (accuracy {b.accuracy:.4f}, macro-F1 {b.macro_f1:.4f}).")
    if "tfidf_logreg" in base.index and not paper.empty:
        t = base.loc["tfidf_logreg"]
        lines.append(f"- TF-IDF + Logistic Regression (emoji kept) reaches accuracy {t.accuracy:.4f}; the best deep model "
                     f"is only {paper.iloc[0].accuracy - t.accuracy:+.4f} above it.")
    if "tfidf_logreg_no_emoji" in base.index:
        n = base.loc["tfidf_logreg_no_emoji"]
        lines.append(f"- The same baseline with emoji removed from the features drops to {n.accuracy:.4f}. "
                     "Most tweets contain emoji, and the labels appear to be derived from emoji, so the task is largely "
                     "emoji recognition. This is a property of the dataset and limits how far the results say anything "
                     "about general Arabic sentiment.")
    if "lstm_baseline" in base.index:
        l = base.loc["lstm_baseline"]
        lines.append(f"- One-layer LSTM baseline: accuracy {l.accuracy:.4f}, macro-F1 {l.macro_f1:.4f}.")
    if "best_epoch" in paper and (paper.best_epoch == 1).all():
        lines.append("- Every paper model reaches its lowest validation loss at epoch 1 and then overfits "
                     "(training accuracy ends near 99%, validation accuracy stays near 89-90%). "
                     "The test numbers therefore come from a model trained for one epoch; the 10-epoch curves are in each model folder.")
    lines += ["", "## 5. Deviations from the paper (honest list)", "",
              "- BiLSTM units (64), CNN filters (128), max sequence length (80) and learning rate (0.001) are not stated "
              "in the paper; these are our choices.",
              "- Model_N is implemented as noise with **no** dropout layers; Model_D as dropout with **no** noise.",
              "- 70/15/15 stratified split instead of the paper's 80/20.",
              "- Different dataset (tweets instead of reviews).", ""]
    (out / "FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return df
