"""Exploratory data analysis -> outputs/01_eda/"""
import pandas as pd
import matplotlib.pyplot as plt


def run_eda(df, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["token_length"] = df["clean_text"].str.split().map(len)
    char_len = df["text"].astype(str).str.len()
    stats = {
        "n_samples": len(df),
        "positive": int((df.label == "positive").sum()),
        "negative": int((df.label == "negative").sum()),
        "unique_texts": int(df.text.nunique()),
        "char_length_mean": float(char_len.mean()), "char_length_min": int(char_len.min()),
        "char_length_max": int(char_len.max()),
        "token_length_mean": float(df.token_length.mean()),
        "token_length_min": int(df.token_length.min()), "token_length_max": int(df.token_length.max()),
    }
    pd.DataFrame([stats]).to_csv(out_dir / "eda_statistics.csv", index=False)

    plt.figure(figsize=(7, 5))
    df.label.value_counts().reindex(["negative", "positive"]).plot(kind="bar")
    plt.title("Binary Sentiment Distribution"); plt.xlabel("Sentiment"); plt.ylabel("Count")
    plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(out_dir / "sentiment_distribution.png", dpi=180); plt.close()

    plt.figure(figsize=(8, 5))
    char_len.plot(kind="hist", bins=50)
    plt.title("Tweet Character Length"); plt.xlabel("Characters"); plt.tight_layout()
    plt.savefig(out_dir / "character_length_histogram.png", dpi=180); plt.close()

    plt.figure(figsize=(8, 5))
    for lab in ["negative", "positive"]:
        df.loc[df.label == lab, "token_length"].plot(kind="hist", bins=40, alpha=0.45, label=lab)
    plt.title("Token Length by Sentiment"); plt.xlabel("Tokens"); plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / "token_length_by_class.png", dpi=180); plt.close()

    pd.concat([df[df.label == "positive"].head(10), df[df.label == "negative"].head(10)])[
        ["text", "label"]].to_csv(out_dir / "sample_tweets.csv", index=False, encoding="utf-8-sig")
    return stats
