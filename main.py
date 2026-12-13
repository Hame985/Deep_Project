"""Entry point.

    python main.py                       # everything
    python main.py --only tfidf_logreg lstm_baseline   # selected models only
    python main.py --report-only         # rebuild outputs/04_comparison from existing results
    python main.py --quick               # tiny smoke test -> outputs_quick/
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ROOT, get_config
from src.utils import Timer, save_json, set_seed, setup_logging
from src.data_loader import detect_columns, load_dataset, prepare_binary
from src.preprocessing import preprocess_dataframe, tokenize_and_pad
from src.eda import run_eda
from src import baselines
from src.paper_model import build_paper_model
from src.train import fit_and_load_best
from src.evaluation import (evaluate_predictions, plot_history, save_error_analysis,
                            save_predictions)
from src.explainability import explain_with_lime
from src.reporting import build_reports

BASELINES = ["tfidf_logreg", "tfidf_logreg_no_emoji", "lstm_baseline"]
PAPER_MODELS = [f"{a}_{s}" for a in ("bilstm", "cnn_bilstm") for s in ("ND", "N", "D")]


def split_data(df, cfg):
    train, rest = train_test_split(df, test_size=cfg.test_size + cfg.val_size,
                                   stratify=df.y, random_state=cfg.seed)
    val, test = train_test_split(rest, test_size=cfg.test_size / (cfg.test_size + cfg.val_size),
                                 stratify=rest.y, random_state=cfg.seed)
    return [d.reset_index(drop=True) for d in (train, val, test)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=BASELINES + PAPER_MODELS)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--no-lime", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    cfg = get_config()
    if args.quick:
        cfg.output_dir = ROOT / "outputs_quick"
        cfg.epochs, cfg.lime_num_examples, cfg.lime_num_samples = 1, 2, 30
    cfg.ensure_dirs()
    log = setup_logging(cfg.output_dir)

    if args.report_only:
        build_reports(cfg)
        return

    set_seed(cfg.seed)
    selected = args.only or (BASELINES + PAPER_MODELS)

    raw = load_dataset(cfg)
    text_col, label_col = detect_columns(raw, cfg)
    df = preprocess_dataframe(prepare_binary(raw, text_col, label_col), cfg)
    if args.quick:
        df = df.sample(3000, random_state=cfg.seed).reset_index(drop=True)
    run_eda(df, cfg.output_dir / "01_eda")

    train_df, val_df, test_df = split_data(df, cfg)
    for n, part in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        log.info("%s: %d | neg=%d | pos=%d", n, len(part), (part.y == 0).sum(), (part.y == 1).sum())

    tr_txt, va_txt, te_txt = (d.clean_text.tolist() for d in (train_df, val_df, test_df))
    y_train, y_val, y_test = train_df.y.values, val_df.y.values, test_df.y.values
    tokenizer, x_train, x_val, x_test, vocab_size = tokenize_and_pad(tr_txt, va_txt, te_txt, cfg)

    cfg_dict = {k: v for k, v in cfg.__dict__.items()}
    save_json({"seed": cfg.seed, "vocab_size": vocab_size, "text_column": text_col,
               "label_column": label_col,
               "split_sizes": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
               "config": cfg_dict}, cfg.output_dir / "run_configuration.json")

    def finish(name, kind, pred, prob, seconds):
        run_dir = cfg.run_dir(name, kind)
        evaluate_predictions(y_test, pred, name, run_dir, seconds)
        save_predictions(test_df.text.values, y_test, pred, prob, run_dir)
        save_error_analysis(run_dir)
        return run_dir

    for name in selected:
        log.info("Training %s", name)
        if name.startswith("tfidf"):
            with Timer() as t:
                model = baselines.train_tfidf_logreg(tr_txt, y_train, cfg,
                                                     keep_emoji=(name == "tfidf_logreg"))
            pred, prob = baselines.predict_tfidf(model, te_txt)
            run_dir = finish(name, "baseline", pred, prob, t.elapsed)
            baselines.save_tfidf(model, run_dir / "model.joblib")
        elif name == "lstm_baseline":
            run_dir = cfg.run_dir(name, "baseline")
            model, secs = fit_and_load_best(baselines.build_lstm_baseline(vocab_size, cfg),
                                            x_train, y_train, x_val, y_val, cfg, run_dir)
            prob = model.predict(x_test, verbose=0).reshape(-1)
            finish(name, "baseline", (prob >= 0.5).astype(int), prob, secs)
            plot_history(pd.read_csv(run_dir / "history.csv"), name, run_dir)
        else:
            arch, setup = name.rsplit("_", 1)
            run_dir = cfg.run_dir(name, "paper")
            model, secs = fit_and_load_best(build_paper_model(vocab_size, cfg, arch, setup),
                                            x_train, y_train, x_val, y_val, cfg, run_dir)
            prob = model.predict(x_test, verbose=0).reshape(-1)
            pred = (prob >= 0.5).astype(int)
            finish(name, "paper", pred, prob, secs)
            plot_history(pd.read_csv(run_dir / "history.csv"), name, run_dir)
            if setup == "ND" and not args.no_lime:
                correct, wrong = np.where(pred == y_test)[0], np.where(pred != y_test)[0]
                half = cfg.lime_num_examples // 2
                chosen = np.concatenate([correct[:half], wrong[:cfg.lime_num_examples - half]])
                explain_with_lime(model, tokenizer, test_df.iloc[chosen].text.tolist(), cfg, run_dir)

    build_reports(cfg)
    log.info("Done.")


if __name__ == "__main__":
    main()
