"""LIME explanations for the ND models -> <run_dir>/lime/"""
import json

import numpy as np
import pandas as pd

from .preprocessing import clean_text


def explain_with_lime(model, tokenizer, raw_texts, cfg, run_dir):
    from lime.lime_text import LimeTextExplainer
    from tensorflow.keras.utils import pad_sequences

    explainer = LimeTextExplainer(class_names=["negative", "positive"], random_state=cfg.seed)

    def predict_fn(texts):
        seq = tokenizer.texts_to_sequences([clean_text(t, cfg) for t in texts])
        x = pad_sequences(seq, maxlen=cfg.max_sequence_length, padding="post", truncating="post")
        p = model.predict(x, verbose=0).reshape(-1)
        return np.column_stack([1 - p, p])

    out_dir = run_dir / "lime"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, text in enumerate(raw_texts[:cfg.lime_num_examples]):
        exp = explainer.explain_instance(text, predict_fn, num_features=12,
                                         num_samples=cfg.lime_num_samples)
        weights = exp.as_list()
        prob = float(predict_fn([text])[0, 1])
        rows.append({"example_index": i, "text": text, "predicted_class": int(prob >= 0.5),
                     "probability_positive": prob,
                     "word_weights": json.dumps(weights, ensure_ascii=False)})
        exp.save_to_file(str(out_dir / f"example_{i}.html"))
        with open(out_dir / f"example_{i}.txt", "w", encoding="utf-8") as f:
            f.write(f"Text: {text}\nLIME weights:\n")
            for word, w in weights:
                f.write(f"{word}\t{w:.6f}\n")
    pd.DataFrame(rows).to_csv(out_dir / "lime_summary.csv", index=False, encoding="utf-8-sig")
