
from __future__ import annotations
import argparse
from typing import Dict, List
from src.utils import load_dataset, save_results, preprocess_text
from src.classifier import RuleBasedClassifier

DEFAULT_KEYWORDS = {
    "sports": ["goal", "match", "score", "player", "team", "coach", "league", "tournament", "win", "defeat"],
    "politics": ["election", "parliament", "government", "policy", "vote", "minister", "bill", "president", "campaign", "reform"],
    "technology": ["ai", "python", "software", "hardware", "app", "robot", "cloud", "data", "algorithm", "startup"],
    "entertainment": ["movie", "film", "music", "actor", "actress", "festival", "concert", "award", "trailer", "series"],
    "business": ["market", "stock", "startup", "revenue", "profit", "deal", "merger", "sales", "company", "economy"],
    "health": ["health", "hospital", "vaccine", "doctor", "virus", "covid", "nutrition", "mental", "treatment", "medicine"],
}

def run(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.input)
    clf = RuleBasedClassifier(keywords=DEFAULT_KEYWORDS, unknown_label="unknown")
    results_rows = []
    for text, actual in dataset:
        pred = clf.predict(text)
        results_rows.append({
            "text": text,
            "predicted": pred,
            "actual": actual,
            "correct": str(pred == actual)
        })
    # Save results
    save_results(args.output, results_rows)
    # Print quick report
    metrics = clf.evaluate(dataset)
    print("Records:", len(dataset))
    print("Accuracy:", round(metrics.get("accuracy", 0.0), 3))
    for k, v in metrics.items():
        if k.startswith("acc_"):
            print(f"{k}: {v:.3f}")

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Rule-based news classifier (Phase 1)")
    p.add_argument("--input", required=True, help="Path to CSV with columns: text,category")
    p.add_argument("--output", required=True, help="Path to save classification results CSV")
    return p

if __name__ == "__main__":
    parser = build_argparser()
    run(parser.parse_args())
