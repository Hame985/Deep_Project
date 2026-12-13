"""Read the raw TSV, detect label/text columns, keep positive/negative only."""
import logging
from pathlib import Path

import pandas as pd


def _read_file(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext in (".tsv", ".txt"):
        # Tweets may contain tabs, so split on the FIRST tab only.
        rows = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line.strip():
                    continue
                parts = line.split("\t", 1)
                if len(parts) == 2:
                    rows.append(parts)
        return pd.DataFrame(rows, columns=[0, 1])
    if ext == ".csv":
        return pd.read_csv(path, sep=None, engine="python", on_bad_lines="skip")
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported dataset format: {ext}")


def find_dataset_file(dataset_dir: Path, configured_file: str) -> Path:
    candidate = dataset_dir / configured_file
    if candidate.exists():
        return candidate
    found = sorted(list(dataset_dir.rglob("*.tsv")) + list(dataset_dir.rglob("*.csv")))
    if not found:
        raise FileNotFoundError(f"Dataset not found: {candidate}")
    logging.warning("Configured dataset not found; using %s", found[0])
    return found[0]


def load_dataset(cfg) -> pd.DataFrame:
    path = find_dataset_file(cfg.dataset_dir, cfg.dataset_file)
    df = _read_file(path)
    print(f"\n=== DATASET: {path.name} | shape={df.shape} ===")
    return df


def detect_columns(df: pd.DataFrame, cfg):
    if cfg.text_column is not None and cfg.label_column is not None:
        return cfg.text_column, cfg.label_column
    cols = list(df.columns)
    text_c = next((c for c in cols if str(c).lower() in
                   ["text", "tweet", "review", "sentence", "content", "comment"]), None)
    label_c = next((c for c in cols if str(c).lower() in
                    ["label", "sentiment", "class", "polarity", "category"]), None)
    if text_c is None and label_c is None and len(cols) >= 2:
        known = {"pos", "positive", "neg", "negative", "neutral", "mix", "mixed"}
        if df.iloc[:, 0].astype(str).str.strip().str.lower().isin(known).mean() > 0.8:
            label_c, text_c = cols[0], cols[1]
    if text_c is None or label_c is None:
        raise ValueError(f"Cannot detect text/label columns among {cols}; set them in config.py")
    return text_c, label_c


def normalize_labels(series: pd.Series) -> pd.Series:
    mapping = {"pos": "positive", "positive": "positive", "1": "positive",
               "neg": "negative", "negative": "negative", "0": "negative",
               "neutral": "neutral", "neu": "neutral",
               "mix": "mixed", "mixed": "mixed"}
    s = series.astype(str).str.strip().str.lower()
    return s.map(lambda x: mapping.get(x, x))


def prepare_binary(df, text_col, label_col) -> pd.DataFrame:
    """Keep positive/negative, drop empty + duplicate (text, label) rows, add y in {0,1}."""
    out = df[[text_col, label_col]].copy()
    out.columns = ["text", "label_raw"]
    out["label"] = normalize_labels(out["label_raw"])
    print("\nLabels before filtering:\n", out["label"].value_counts().to_string())
    out["text"] = out["text"].fillna("").astype(str)
    before = len(out)
    out = out[out["label"].isin(["positive", "negative"])]
    out = out[out["text"].str.strip().ne("")]
    out = out.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
    out["y"] = out["label"].map({"negative": 0, "positive": 1}).astype(int)
    print(f"Rows: {before} -> {len(out)} after binary filter + de-duplication")
    return out
