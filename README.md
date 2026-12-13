# Noisy Deep Explainable Model for Arabic Sentiment Analysis

Re-implementation of *Arabic Sentiment Analysis with Noisy Deep Explainable Model* (arXiv:2309.13731)
on a **different dataset**: ~58k Arabic tweets labelled positive / negative / mixed
(`dataset/arabic_tweets_tsv/20190413/3labels/Arabic_tweets_20190413.tsv`).
The paper uses Arabic *reviews* (LABR, HTL); we use *tweets*, so our numbers are compared with the paper's
as a cross-dataset comparison, not as a replication.

## Repository layout

```
main.py                 entry point (runs the whole pipeline)
requirements.txt
src/                    all code (see docs/PROJECT_GUIDE.md for what each file does)
dataset/                the tweet dataset (TSV)
outputs/                every result, organised per model (see docs/OUTPUTS_GUIDE.md)
  01_eda/               dataset statistics and plots
  02_baselines/         TF-IDF + Logistic Regression (x2) and a one-layer LSTM
  03_paper_models/      BiLSTM and CNN-BiLSTM, each in ND / N / D setups
  04_comparison/        model table, chart, paper-vs-ours table, FINAL_REPORT.md
  logs/run.log
docs/                   PAPER_METHODOLOGY.md, PROJECT_GUIDE.md, OUTPUTS_GUIDE.md
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Google Colab: upload the folder, then `!pip install -r requirements.txt` and `!python main.py`.
Tested with Python 3.12, TensorFlow 2.22, scikit-learn 1.9. The original run used TensorFlow 2.21 on Colab (CPU).

## Run

```bash
python main.py                                   # all models (about 1.5 h on CPU)
python main.py --only tfidf_logreg lstm_baseline # selected models only
python main.py --only bilstm_ND --no-lime        # one model, skip LIME
python main.py --report-only                     # rebuild outputs/04_comparison from existing results
python main.py --quick                           # 1-epoch smoke test on 3,000 tweets -> outputs_quick/
```

Model names: `tfidf_logreg`, `tfidf_logreg_no_emoji`, `lstm_baseline`,
`bilstm_ND`, `bilstm_N`, `bilstm_D`, `cnn_bilstm_ND`, `cnn_bilstm_N`, `cnn_bilstm_D`.
All settings (paths, split, seed, hyper-parameters) are in `src/config.py`; values the paper does **not** specify
are marked there as "our choice".

## How this repository meets the project rules

| Rule | Where |
|---|---|
| Same layers and settings as the paper | `src/paper_model.py`; settings in `src/config.py`. Deviations are listed below |
| Train the model ourselves on the new dataset | `main.py` -> `src/train.py` |
| Train / validation / test split; tune on validation only; test used once | `main.py::split_data` (stratified 70/15/15, seed 42); best epoch chosen by validation loss in `src/train.py`; test set only in `evaluate_predictions` |
| Simple course baseline on the same split | `src/baselines.py`: one-layer LSTM (`lstm_baseline`) and TF-IDF + Logistic Regression |
| Paper's metrics + accuracy, confusion matrix, per-class P/R/F1 | `src/evaluation.py`, `src/reporting.py` -> `outputs/*/*/metrics.csv`, `classification_report.txt`, `confusion_matrix.png`, `outputs/04_comparison/paper_vs_ours.csv` |
| Training and validation curves | `loss_curve.png` and `accuracy_curve.png` in every deep-model folder |
| Fixed random seeds | `src/utils.py::set_seed` (seed 42, TensorFlow op determinism) and `random_state` in the split |
| Our results compared with the paper's | `outputs/04_comparison/paper_vs_ours.csv` and `FINAL_REPORT.md` |

## Results (test set, 5,334 tweets)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + LogReg, emoji removed from features | 0.6736 | 0.6731 |
| TF-IDF + LogReg | 0.9051 | 0.9051 |
| One-layer LSTM | 0.9089 | 0.9089 |
| BiLSTM  ND / N / D | 0.9102 / 0.8948 / 0.9113 | 0.9102 / 0.8943 / 0.9113 |
| CNN-BiLSTM  ND / N / D | 0.8984 / 0.9008 / 0.9074 | 0.8982 / 0.9005 / 0.9073 |

Paper (different datasets): LABR accuracy 0.88; HTL accuracy 0.9364 (BiLSTM ND) and 0.9478 (CNN-BiLSTM ND).

## Things to know before presenting

* **The labels look emoji-derived.** About 83-84% of positive/negative tweets (and every "mixed" tweet) contain emoji.
  A plain TF-IDF model that can see emoji reaches 0.905; the same model with emoji dropped reaches 0.674.
  So the deep models beat a good classical baseline by well under one point, and the task is largely emoji recognition.
  Please confirm the dataset's labelling method before claiming anything about general Arabic sentiment.
* **All paper models reach their best validation loss at epoch 1**, then overfit (train ~99%, validation ~89%).
  Test numbers come from that epoch-1 checkpoint. The paper's claim that Gaussian noise reduces overfitting
  is not visible here: the train-validation gap is about 10 points for every setup.
* Remaining duplicates: de-duplication is done on raw text, so ~190 tweets share the same cleaned text, and ~0.9% of
  test tweets have a cleaned duplicate in the training set. The effect is small but not zero.

## Deviations from the paper

* BiLSTM units (64), CNN filters (128), max sequence length (80) and learning rate (0.001) are not given in the paper.
* Model_N is implemented as noise with **no** dropout layers; Model_D as dropout with **no** noise. Check this against
  the paper's wording ("noise without the immediate dropout") before the presentation.
* 70/15/15 split instead of 80/20, because a validation set is required.
* Best-validation-loss checkpoint is used instead of the final epoch.
* Different dataset (tweets instead of reviews).

## Provenance of the results

* `bilstm_*`, `cnn_bilstm_*` and `tfidf_logreg_no_emoji` come from the team's own Colab run (27 Nov 2026), moved here unchanged
  (the no-emoji baseline is the original TF-IDF run).
* `tfidf_logreg` (emoji kept) and `lstm_baseline` were added afterwards and run on CPU with TensorFlow 2.22.
  Re-run them on your own machine with `python main.py --only tfidf_logreg lstm_baseline` if you want everything
  to come from one environment.
* Trained models (`*.keras`, `*.joblib`) are git-ignored because of their size.

## Academic integrity and authorship

The course rules restrict the use of AI tools for writing project code. This repository was restructured and extended
with AI assistance. Declare that as your course policy requires and make sure every member can explain every file
before submitting. Each member should commit their own work under their own account.
