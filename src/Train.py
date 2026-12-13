"""The paper's architecture (BiLSTM and CNN-BiLSTM, three noise/dropout setups)."""
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_paper_model(vocab_size, cfg, architecture="bilstm", setup="ND"):
    """
    Embedding -> [Conv1D(ReLU, k=3) if cnn_bilstm] -> BiLSTM -> GlobalMaxPool1D
      -> Dense128 -> [Dropout] -> Dense64 -> [Dropout] -> Dense32
      -> [GaussianNoise] -> Dense1(sigmoid)

    setup "ND": dropout + noise   | "N": noise only (no dropout) | "D": dropout only (no noise)
    Values not given in the paper (marked in config.py): BiLSTM units, CNN filters,
    max sequence length, learning rate.
    """
    use_dropout = setup in ("ND", "D")
    use_noise = setup in ("ND", "N")

    inp = layers.Input(shape=(cfg.max_sequence_length,), name="input_ids")
    x = layers.Embedding(vocab_size, cfg.embedding_dim, name="embedding")(inp)
    if architecture == "cnn_bilstm":
        x = layers.Conv1D(cfg.cnn_filters, cfg.cnn_kernel_size, activation="relu",
                          padding="same", name="cnn_relu")(x)
    x = layers.Bidirectional(layers.LSTM(cfg.bilstm_units, return_sequences=True), name="bilstm")(x)
    x = layers.GlobalMaxPooling1D(name="global_max_pool")(x)

    x = layers.Dense(cfg.dense_units[0], activation="relu", name="dense_128")(x)
    if use_dropout:
        x = layers.Dropout(cfg.dropout_rate, name="dropout_1")(x)
    x = layers.Dense(cfg.dense_units[1], activation="relu", name="dense_64")(x)
    if use_dropout:
        x = layers.Dropout(cfg.dropout_rate, name="dropout_2")(x)
    x = layers.Dense(cfg.dense_units[2], activation="relu", name="dense_32")(x)
    if use_noise:
        x = layers.GaussianNoise(cfg.noise_stddev, name="gaussian_noise")(x)
    out = layers.Dense(1, activation="sigmoid", name="sentiment")(x)

    model = Model(inp, out, name=f"{architecture}_{setup}")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model
