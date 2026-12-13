# Final Report

## 1. Dataset and split

- Samples after filtering to positive/negative and removing duplicates: **35556** (positive 17838, negative 17718).
- Mixed/neutral tweets are excluded (binary task).
- Stratified split, seed 42: train **24889** / validation **5333** / test **5334**.
- Models are tuned on validation only (checkpoint = lowest validation loss); the test set is used once for the numbers below.

## 2. Results on the test set

| model | accuracy | macro_precision | macro_recall | macro_f1 | f1_negative | f1_positive | overfit_gap |
|---|---|---|---|---|---|---|---|
| lstm_baseline | 0.9089 | 0.9091 | 0.9089 | 0.9089 | 0.9097 | 0.9080 | 0.1065 |
| tfidf_logreg | 0.9051 | 0.9061 | 0.9051 | 0.9051 | 0.9025 | 0.9077 | - |
| tfidf_logreg_no_emoji | 0.6736 | 0.6748 | 0.6737 | 0.6731 | 0.6855 | 0.6608 | - |
| bilstm_D | 0.9113 | 0.9115 | 0.9113 | 0.9113 | 0.9101 | 0.9126 | 0.1060 |
| bilstm_N | 0.8948 | 0.9029 | 0.8946 | 0.8943 | 0.8865 | 0.9020 | 0.1008 |
| bilstm_ND | 0.9102 | 0.9106 | 0.9101 | 0.9102 | 0.9085 | 0.9118 | 0.1005 |
| cnn_bilstm_D | 0.9074 | 0.9087 | 0.9073 | 0.9073 | 0.9044 | 0.9102 | 0.1099 |
| cnn_bilstm_N | 0.9008 | 0.9053 | 0.9006 | 0.9005 | 0.8950 | 0.9060 | 0.1075 |
| cnn_bilstm_ND | 0.8984 | 0.9012 | 0.8982 | 0.8982 | 0.8936 | 0.9027 | 0.1030 |

Test metrics come from the checkpoint with the lowest validation loss (`best_epoch`). `train_accuracy` and `val_accuracy` are taken after the last epoch, and `overfit_gap` = train - validation accuracy at that epoch (the paper reports train - test; we use validation so the test set stays untouched during training).

## 3. Comparison with the paper

| source | dataset | model | train_accuracy | test_accuracy | overfit_gap | f1_negative | f1_positive |
|---|---|---|---|---|---|---|---|
| Paper | LABR | BiLSTM ND | - | 0.8800 | - | 0.5800 | 0.9300 |
| Paper | LABR | CNN-BiLSTM ND | - | 0.8800 | 0.1100 | 0.5600 | 0.9300 |
| Paper | HTL | BiLSTM ND | 0.9972 | 0.9364 | 0.0608 | - | - |
| Paper | HTL | CNN-BiLSTM ND | 0.9985 | 0.9478 | 0.0507 | - | - |
| Paper | HTL | CNN-BiLSTM N | - | 0.9365 | - | - | - |
| Paper | HTL | CNN-BiLSTM D | - | 0.9202 | - | - | - |
| Ours | Arabic tweets (binary) | bilstm_D | 0.9937 | 0.9113 | 0.1060 | 0.9101 | 0.9126 |
| Ours | Arabic tweets (binary) | bilstm_N | 0.9915 | 0.8948 | 0.1008 | 0.8865 | 0.9020 |
| Ours | Arabic tweets (binary) | bilstm_ND | 0.9917 | 0.9102 | 0.1005 | 0.9085 | 0.9118 |
| Ours | Arabic tweets (binary) | cnn_bilstm_D | 0.9933 | 0.9074 | 0.1099 | 0.9044 | 0.9102 |
| Ours | Arabic tweets (binary) | cnn_bilstm_N | 0.9929 | 0.9008 | 0.1075 | 0.8950 | 0.9060 |
| Ours | Arabic tweets (binary) | cnn_bilstm_ND | 0.9924 | 0.8984 | 0.1030 | 0.8936 | 0.9027 |

The paper uses LABR and HTL (Arabic **reviews**); we use Arabic **tweets**, so this is a cross-dataset comparison, not a replication. The paper also uses an 80/20 split; we use 70/15/15 because the project rules require a validation set.

## 4. Findings

- Best paper-model on test macro-F1: **bilstm_D** (accuracy 0.9113, macro-F1 0.9113).
- TF-IDF + Logistic Regression (emoji kept) reaches accuracy 0.9051; the best deep model is only +0.0062 above it.
- The same baseline with emoji removed from the features drops to 0.6736. Most tweets contain emoji, and the labels appear to be derived from emoji, so the task is largely emoji recognition. This is a property of the dataset and limits how far the results say anything about general Arabic sentiment.
- One-layer LSTM baseline: accuracy 0.9089, macro-F1 0.9089.
- Every paper model reaches its lowest validation loss at epoch 1 and then overfits (training accuracy ends near 99%, validation accuracy stays near 89-90%). The test numbers therefore come from a model trained for one epoch; the 10-epoch curves are in each model folder.

## 5. Deviations from the paper (honest list)

- BiLSTM units (64), CNN filters (128), max sequence length (80) and learning rate (0.001) are not stated in the paper; these are our choices.
- Model_N is implemented as noise with **no** dropout layers; Model_D as dropout with **no** noise.
- 70/15/15 stratified split instead of the paper's 80/20.
- Different dataset (tweets instead of reviews).
