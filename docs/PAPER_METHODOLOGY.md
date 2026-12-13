# Paper methodology extraction

Source: *Arabic Sentiment Analysis with Noisy Deep Explainable Model* (arXiv:2309.13731v2, 29 Nov 2023).

## Problem and method
The paper proposes explainable Arabic sentiment classification using:
- BiLSTM
- CNN-BiLSTM
- Gaussian noise layer to reduce overfitting
- LIME local surrogate explanations

The preprocessing described by the paper removes special characters, tokenizes words, maps words to indexes, and pads sequences.

## Architecture
Figure 1 shows:
Embedding -> Bi-directional LSTM -> Global MaxPool1D -> Dense -> Dropout -> Dense -> Dropout -> Noise -> Dense output.

Section 4.2 states:
- vocabulary size: 10,000
- embedding dimension: 100
- dense layers: 128, 64, 32, 1
- ReLU for hidden dense layers
- sigmoid for final layer
- CNN-BiLSTM adds Conv1D with ReLU and kernel size 3
- dropout: 0.5
- Gaussian noise: 0.75
- optimizer: Adam
- loss: binary cross-entropy
- metric: accuracy
- batch size: 64
- epochs: 10
- 80% train / 20% test in the paper

The paper does not specify in the visible experimental setup:
- BiLSTM hidden-unit count
- CNN filter count
- maximum sequence length
- learning rate

This project exposes those values in config.py and labels them implementation choices rather than paper facts.

## Setups
- Model_ND: noise + dropout
- Model_N: noise without the immediate dropout before the noise layer
- Model_D: dropout without noise

## Original paper results
### LABR
- BiLSTM ND: test accuracy 0.88; class 0 precision 0.62, recall 0.55, F1 0.58; class 1 precision 0.92, recall 0.94, F1 0.93.
- CNN-BiLSTM ND: test accuracy 0.88; class 0 precision 0.63, recall 0.50, F1 0.56; class 1 precision 0.91, recall 0.95, F1 0.93.
- CNN-BiLSTM ND overfit reported: 11%.

### HTL
- BiLSTM ND: train accuracy 99.72%, test accuracy 93.64%, overfit 6.08%.
- CNN-BiLSTM ND: train accuracy 99.85%, test accuracy 94.78%, overfit 5.07%.
- CNN-BiLSTM N: test accuracy 93.65%.
- CNN-BiLSTM D: test accuracy 92.02%.

## Dataset mismatch
The paper evaluates LABR and HTL Arabic review datasets. This project applies the same model family to ASTD Arabic tweets, so the comparison is cross-dataset, not a direct replication.
