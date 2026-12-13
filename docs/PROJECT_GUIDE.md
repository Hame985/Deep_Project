# Project guide: what each file does

Pseudocode only. Identifiers match the code.

## main.py (entry point)
```
parse arguments (--only, --report-only, --no-lime, --quick)
if report-only: build comparison files and stop
load config, create output folders, set random seed
raw   = load_dataset()                       # read the TSV
df    = prepare_binary(raw)                  # keep positive/negative, drop duplicates
df    = preprocess_dataframe(df)             # clean the tweets
run_eda(df)                                  # -> outputs/01_eda
train, val, test = split_data(df)            # stratified 70/15/15, seed 42
tokenizer, x_train, x_val, x_test = tokenize_and_pad(...)   # fit on train only
save run_configuration.json
for each selected model:
    train it (sklearn fit, or Keras fit with best-validation-loss checkpoint)
    predict on the test set (once)
    evaluate_predictions -> metrics, report, confusion matrix
    save predictions and error analysis
    for deep models: plot training/validation curves
    for ND paper models: run LIME on 3 correct + 3 wrong test tweets
build_reports()                              # -> outputs/04_comparison
```

## src/config.py
```
Config dataclass = every setting in one place (paths, seed, split sizes, preprocessing switches,
                   TF-IDF settings, model sizes, dropout/noise, batch size, epochs, LIME sizes)
run_dir(name, kind) = outputs/<02_baselines|03_paper_models>/<name>/  (creates it)
get_config()        = Config(), optionally overriding the dataset file from $DATASET_FILE
```

## src/utils.py
```
set_seed       : seed python, numpy and TensorFlow; enable deterministic ops
setup_logging  : log to console and outputs/logs/run.log
save_json      : write a dict as JSON
Timer          : context manager measuring elapsed seconds
```

## src/data_loader.py
```
_read_file          : TSV -> split each line on the FIRST tab -> DataFrame(label, text)
find_dataset_file   : use the configured path, else the first .tsv/.csv found under dataset/
detect_columns      : find which column is the label and which is the text
normalize_labels    : pos/neg/mix/... -> positive/negative/neutral/mixed
prepare_binary      : keep positive+negative, drop empty and duplicate (text, label), add y in {0,1}
```

## src/preprocessing.py
```
clean_text:  remove URLs and @mentions
             normalise Arabic (diacritics, tatweel, alef/ya/ta-marbuta variants)
             collapse letters repeated 3+ times to 2
             replace punctuation by spaces, keep letters, digits and emoji
tokenize_and_pad: fit a Keras Tokenizer (10,000 words) on TRAIN text only
                  convert train/val/test to integer sequences, pad/truncate to 80 (post)
```

## src/eda.py
```
compute counts and length statistics        -> eda_statistics.csv
plot class balance, character length, token length by class
save 20 sample tweets                       -> sample_tweets.csv
```

## src/baselines.py
```
train_tfidf_logreg(keep_emoji):  TF-IDF(1-2 grams, 30k features) -> Logistic Regression
                                 keep_emoji=True splits on whitespace (emoji are features)
                                 keep_emoji=False uses sklearn's default tokenizer (drops emoji)
build_lstm_baseline:             Embedding(masked) -> LSTM(64) -> Dense(1, sigmoid)
```

## src/paper_model.py
```
build_paper_model(architecture, setup):
    Embedding(100)
    [Conv1D(128, k=3, ReLU) if cnn_bilstm]
    BiLSTM(64) -> GlobalMaxPool
    Dense128 -> [Dropout 0.5] -> Dense64 -> [Dropout 0.5] -> Dense32
    [GaussianNoise 0.75] -> Dense1(sigmoid)
    setup ND = dropout + noise, N = noise only, D = dropout only
    compile: Adam, binary cross-entropy, accuracy
```

## src/train.py
```
fit_and_load_best:
    fit for 10 epochs, batch 64, validate each epoch
    checkpoint = lowest validation loss -> model.keras
    log every epoch                      -> history.csv
    reload and return the best checkpoint
```

## src/evaluation.py
```
evaluate_predictions : accuracy, per-class precision/recall/F1, macro averages
                       -> metrics.csv, classification_report.txt, confusion_matrix.png
save_predictions     : text, true label, predicted label, probability -> predictions.csv
save_error_analysis  : first 100 false positives / false negatives    -> error_analysis.csv
plot_history         : train vs validation loss and accuracy curves   -> loss_curve.png, accuracy_curve.png
```

## src/explainability.py
```
explain_with_lime:
    wrap the model as predict_fn(raw text) = clean -> tokenize -> pad -> probabilities
    for each chosen test tweet: LimeTextExplainer -> top 12 word weights
    save example_i.html (visual), example_i.txt (weights), lime_summary.csv
```

## src/reporting.py
```
collect_results : read every outputs/*/*/metrics.csv (+ history.csv for train/val accuracy, best epoch)
plot_comparison : bar chart of accuracy and macro-F1
paper_vs_ours   : paper's reported numbers next to ours
build_reports   : write model_comparison.csv/.png, paper_vs_ours.csv, FINAL_REPORT.md
```
