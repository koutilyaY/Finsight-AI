"""
real_data/sentiment_eval.py

Evaluate the project's FinBERT sentiment component against REAL human labels.

Dataset: Financial PhraseBank (Malo et al., 2014) — ~4,800 sentences from
financial news, each labelled positive / negative / neutral by finance-savvy
annotators. We use the `sentences_50agree` config (labels where >=50% of
annotators agreed), loaded via HuggingFace `datasets`.

Model: ProsusAI/finbert — the exact model the Silver layer uses
(processing/silver/news_silver.py).

Output: a real confusion matrix, accuracy and macro-F1. This is the honest
answer to "how good is the sentiment component" — no hand-picked examples,
no assumed number.
"""
import argparse
import json
from datetime import datetime, timezone

LABELS = ["negative", "neutral", "positive"]


def load_phrasebank(config: str = "sentences_50agree", limit: int | None = None):
    """
    Load Financial PhraseBank via HuggingFace datasets.

    Returns (sentences, gold_labels) where gold_labels are strings in LABELS.
    The dataset encodes label as int: 0=negative, 1=neutral, 2=positive.
    """
    from datasets import load_dataset

    ds = load_dataset("financial_phrasebank", config, split="train",
                      trust_remote_code=True)
    sentences = ds["sentence"]
    gold_idx = ds["label"]
    gold = [LABELS[i] for i in gold_idx]

    if limit is not None:
        sentences = sentences[:limit]
        gold = gold[:limit]
    return list(sentences), gold


def load_finbert():
    """Load the same FinBERT pipeline the Silver layer uses."""
    from transformers import pipeline
    return pipeline(
        "text-classification",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
        device=-1,
        truncation=True,
        max_length=512,
    )


def predict(finbert, sentences, batch_size: int = 32):
    """Run FinBERT over the sentences, return predicted label strings."""
    preds = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i:i + batch_size]
        results = finbert(batch)
        preds.extend(r["label"].lower() for r in results)
    return preds


def evaluate(gold, pred) -> dict:
    """Compute accuracy, macro-F1, per-class F1 and the confusion matrix."""
    from sklearn.metrics import (
        accuracy_score, f1_score, classification_report, confusion_matrix,
    )

    acc = accuracy_score(gold, pred)
    macro_f1 = f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)
    weighted_f1 = f1_score(gold, pred, labels=LABELS, average="weighted", zero_division=0)
    report = classification_report(
        gold, pred, labels=LABELS, zero_division=0, output_dict=True
    )
    cm = confusion_matrix(gold, pred, labels=LABELS).tolist()

    return {
        "n": len(gold),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class_f1": {
            label: round(float(report[label]["f1-score"]), 4) for label in LABELS
        },
        "confusion_matrix": {"labels": LABELS, "matrix": cm},
    }


def run(config: str = "sentences_50agree", limit: int | None = None) -> dict:
    print(f"Loading Financial PhraseBank ({config}) ...")
    sentences, gold = load_phrasebank(config, limit)
    print(f"  {len(sentences)} labelled sentences")

    print("Loading FinBERT (ProsusAI/finbert) ...")
    finbert = load_finbert()

    print(f"Scoring {len(sentences)} sentences with FinBERT ...")
    pred = predict(finbert, sentences)

    metrics = evaluate(gold, pred)
    metrics.update({
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": f"Financial PhraseBank ({config})",
        "model": "ProsusAI/finbert",
    })
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="sentences_50agree",
                        help="PhraseBank agreement config "
                             "(sentences_50agree | 66 | 75 | allagree).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only the first N sentences (for a quick smoke run).")
    args = parser.parse_args()

    metrics = run(args.config, args.limit)
    print("\n=== FinBERT on Financial PhraseBank (REAL labels) ===")
    print(json.dumps(metrics, indent=2))
