"""Baselines trained on the SAME split as the paper models.

1. TF-IDF + Logistic Regression (classical)
   - keep_emoji=True  : tokens are split on whitespace, so emoji are features.
   - keep_emoji=False : scikit-learn default token pattern, which silently DROPS emoji
                        (kept only as an ablation: it shows how much the labels depend on emoji).
2. One-layer LSTM (the "simple baseline from the course").
"""
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

DEFAULT_TOKEN_PATTERN = r"(?u)\b\w\w+\b"
WHITESPACE_TOKEN_PATTERN = r"\S+"


def train_tfidf_logreg(train_texts, y_train, cfg, keep_emoji=True):
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=cfg.tfidf_max_features, ngram_range=cfg.tfidf_ngram_range,
            sublinear_tf=True,
            token_pattern=WHITESPACE_TOKEN_PATTERN if keep_emoji else DEFAULT_TOKEN_PATTERN)),
        ("clf", LogisticRegression(C=cfg.logistic_c, max_iter=cfg.logistic_max_iter)),
    ])
    return model.fit(train_texts, y_train)


def predict_tfidf(model, texts):
    return model.predict(texts), model.predict_proba(texts)[:, 1]


def save_tfidf(model, path):
    joblib.dump(model, path)


def build_lstm_baseline(vocab_size, cfg):
    """Embedding -> LSTM(1 layer) -> Dense(sigmoid). No noise, no dropout."""
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    inp = layers.Input(shape=(cfg.max_sequence_length,), name="input_ids")
    # mask_zero: sequences are post-padded, so without masking the single LSTM would read the
    # trailing zeros last and lose the signal (accuracy stays at 50%).
    x = layers.Embedding(vocab_size, cfg.embedding_dim, mask_zero=True, name="embedding")(inp)
    x = layers.LSTM(cfg.bilstm_units, name="lstm")(x)
    out = layers.Dense(1, activation="sigmoid", name="sentiment")(x)
    model = Model(inp, out, name="lstm_baseline")
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg.learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model
