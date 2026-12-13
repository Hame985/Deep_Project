"""Text cleaning + Keras tokenisation/padding (tokenizer is fit on TRAIN only)."""
import re
import unicodedata

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"


def normalize_arabic(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = ARABIC_DIACRITICS.sub("", text).replace(TATWEEL, "")
    text = re.sub("[إأآٱ]", "ا", text)
    return (text.replace("ى", "ي").replace("ة", "ه")
                .replace("ؤ", "و").replace("ئ", "ي"))


def collapse_repeated_chars(text: str) -> str:
    return re.sub(r"(.)\1{2,}", r"\1\1", text)   # keep at most 2 repeats


def clean_text(text: str, cfg) -> str:
    text = str(text)
    if cfg.remove_urls:
        text = URL_RE.sub(" ", text)
    if cfg.remove_mentions:
        text = MENTION_RE.sub(" ", text)
    if cfg.remove_hashtag_symbol:
        text = text.replace("#", "")
    if cfg.normalize_arabic:
        text = normalize_arabic(text)
    if cfg.collapse_repeated_chars:
        text = collapse_repeated_chars(text)
    if cfg.remove_punctuation:
        # keep letters, digits, whitespace and emoji (Unicode category "So")
        text = "".join(ch if (ch.isalnum() or ch.isspace() or unicodedata.category(ch) == "So")
                       else " " for ch in text)
    if cfg.lowercase_latin:
        text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def preprocess_dataframe(df, cfg):
    out = df.copy()
    out["clean_text"] = out["text"].map(lambda x: clean_text(x, cfg))
    return out[out["clean_text"].str.len() > 0].reset_index(drop=True)


def tokenize_and_pad(train_texts, val_texts, test_texts, cfg):
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.utils import pad_sequences

    tok = Tokenizer(num_words=cfg.max_vocab_size, oov_token="<OOV>", filters="")
    tok.fit_on_texts(train_texts)

    def encode(texts):
        return pad_sequences(tok.texts_to_sequences(texts), maxlen=cfg.max_sequence_length,
                             padding="post", truncating="post")

    vocab_size = min(cfg.max_vocab_size, len(tok.word_index) + 1)
    return tok, encode(train_texts), encode(val_texts), encode(test_texts), vocab_size
