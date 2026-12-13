# Outputs guide: what each result is and which code produces it

Everything is under `outputs/`. `<model>` is one of the model folder names listed in the README.

| Path | What it is | Produced by |
|---|---|---|
| `run_configuration.json` | Settings, split sizes, vocabulary size of the last run | `main.py` (`save_json`) |
| `logs/run.log` | Timestamped log (Colab run first, later runs appended) | `utils.setup_logging` |
| **01_eda/** | | |
| `eda_statistics.csv` | Counts, character and token length statistics | `eda.run_eda` |
| `sentiment_distribution.png` | Positive vs negative counts | `eda.run_eda` |
| `character_length_histogram.png` | Tweet length in characters | `eda.run_eda` |
| `token_length_by_class.png` | Token length per class | `eda.run_eda` |
| `sample_tweets.csv` | 10 positive + 10 negative raw tweets | `eda.run_eda` |
| **02_baselines/\<model\>/** and **03_paper_models/\<model\>/** | One folder per model | |
| `metrics.csv` | Accuracy, per-class precision/recall/F1, macro averages, training seconds (test set) | `evaluation.evaluate_predictions` |
| `classification_report.txt` | scikit-learn report (same numbers, readable) | `evaluation.evaluate_predictions` |
| `confusion_matrix.png` | 2x2 confusion matrix on the test set | `evaluation.evaluate_predictions` |
| `predictions.csv` | Every test tweet with true label, prediction, probability | `evaluation.save_predictions` |
| `error_analysis.csv` | First 100 mistakes labelled false_positive / false_negative | `evaluation.save_error_analysis` |
| `history.csv` | Loss/accuracy per epoch for train and validation (deep models, epoch is 0-based) | Keras `CSVLogger` in `train.fit_and_load_best` |
| `loss_curve.png`, `accuracy_curve.png` | Training vs validation curves | `evaluation.plot_history` |
| `model.keras` / `model.joblib` | Trained model (best validation checkpoint) - git-ignored | `train.py` / `baselines.save_tfidf` |
| `lime/example_i.html`, `.txt`, `lime_summary.csv` | LIME explanations of 6 test tweets (3 correct, 3 wrong); **ND models only** | `explainability.explain_with_lime` |
| **04_comparison/** | | |
| `model_comparison.csv` | All models side by side, plus train/val accuracy, overfit gap, best epoch | `reporting.collect_results` |
| `model_comparison.png` | Accuracy and macro-F1 bar chart | `reporting.plot_comparison` |
| `paper_vs_ours.csv` | Paper's reported numbers vs ours | `reporting.paper_vs_ours` |
| `FINAL_REPORT.md` | Written summary with tables, findings and deviations | `reporting.build_reports` |

Model folders: `02_baselines/` = `tfidf_logreg` (emoji kept), `tfidf_logreg_no_emoji` (original run, emoji dropped by the default
tokenizer), `lstm_baseline`. `03_paper_models/` = `bilstm_ND|N|D`, `cnn_bilstm_ND|N|D`.

Notes
* `history.csv` has one row per epoch; row 0 is epoch 1. `best_epoch` in `model_comparison.csv` is 1-based.
* `train_accuracy` / `val_accuracy` / `overfit_gap` in `model_comparison.csv` are taken after the last epoch;
  the test metrics come from the best-validation-loss checkpoint.
* Files removed from the original export: `__pycache__/`, `ACTUAL_EXECUTION_NOTE.md` (said the deep models were not run, which is no longer true),
  the old `FINAL_REPORT.md` / `FINAL_RESULTS_TABLE.csv` / `paper_vs_astd_note.csv` (superseded by `04_comparison/`),
  `outputs/logs/*_training.csv` and `outputs/metrics/*_history.csv` (identical duplicates; verified), and the old line-style comparison chart.
