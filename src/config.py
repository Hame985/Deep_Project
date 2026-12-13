"""Central configuration. Every experiment setting lives here."""
from dataclasses import dataclass
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent

BASELINE_DIR = "02_baselines"
PAPER_DIR = "03_paper_models"


@dataclass
class Config:
    # ---- Dataset -------------------------------------------------------
    dataset_dir: Path = ROOT / "dataset"
    dataset_file: str = "arabic_tweets_tsv/20190413/3labels/Arabic_tweets_20190413.tsv"
    text_column: str | None = None      # None -> auto-detect
    label_column: str | None = None

    # ---- Reproducibility / split (70 / 15 / 15, stratified) -------------
    seed: int = 42
    test_size: float = 0.15
    val_size: float = 0.15

    # ---- Preprocessing -------------------------------------------------
    max_vocab_size: int = 10_000        # paper
    max_sequence_length: int = 80       # NOT in paper (our choice)
    normalize_arabic: bool = True
    remove_urls: bool = True
    remove_mentions: bool = True
    remove_hashtag_symbol: bool = False
    remove_punctuation: bool = True
    collapse_repeated_chars: bool = True
    lowercase_latin: bool = True

    # ---- Classical baseline (TF-IDF + Logistic Regression) -------------
    tfidf_max_features: int = 30_000
    tfidf_ngram_range: tuple[int, int] = (1, 2)
    logistic_c: float = 1.0
    logistic_max_iter: int = 1000

    # ---- Paper model ---------------------------------------------------
    embedding_dim: int = 100            # paper
    bilstm_units: int = 64              # NOT in paper (our choice)
    cnn_filters: int = 128              # NOT in paper (our choice)
    cnn_kernel_size: int = 3            # paper
    dropout_rate: float = 0.5           # paper
    noise_stddev: float = 0.75          # paper
    dense_units: tuple[int, int, int] = (128, 64, 32)   # paper
    learning_rate: float = 0.001        # NOT in paper (our choice)
    batch_size: int = 64                # paper
    epochs: int = 10                    # paper

    # ---- LIME ----------------------------------------------------------
    lime_num_examples: int = 6
    lime_num_samples: int = 500

    # ---- Output --------------------------------------------------------
    output_dir: Path = ROOT / "outputs"
    verbose: int = 2      # 2 = one log line per epoch (1 prints a progress bar)

    def __post_init__(self):
        self.dataset_dir = Path(self.dataset_dir)
        self.output_dir = Path(self.output_dir)

    @property
    def dataset_path(self) -> Path:
        return self.dataset_dir / self.dataset_file

    def run_dir(self, name: str, kind: str) -> Path:
        """Folder holding every artefact of one model. kind = 'baseline' | 'paper'."""
        group = BASELINE_DIR if kind == "baseline" else PAPER_DIR
        path = self.output_dir / group / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def ensure_dirs(self):
        for sub in ["01_eda", BASELINE_DIR, PAPER_DIR, "04_comparison", "logs"]:
            (self.output_dir / sub).mkdir(parents=True, exist_ok=True)


def get_config() -> Config:
    cfg = Config()
    env_file = os.getenv("DATASET_FILE")
    if env_file:
        cfg.dataset_file = env_file
    return cfg
