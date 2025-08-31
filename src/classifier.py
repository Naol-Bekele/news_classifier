
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
from .utils import preprocess_text

@dataclass
class RuleBasedClassifier:
    """A simple keyword-matching classifier.


    attributes:

        keywords: Mapping category -> list of keywords

        unknown_label: label used when no category scores > 0

    """
    keywords: Dict[str, List[str]] = field(default_factory=dict)
    unknown_label: str = "unknown"

    def score_tokens(self, tokens: List[str]) -> Dict[str, int]:
        scores: Dict[str, int] = {cat: 0 for cat in self.keywords}
        for cat, words in self.keywords.items():
            word_set = set(w.lower() for w in words)
            for t in tokens:
                if t in word_set:
                    scores[cat] += 1
        return scores

    def predict_from_tokens(self, tokens: List[str]) -> str:
        scores = self.score_tokens(tokens)
        # pick category with highest score; tie -> unknown
        best_cat = None
        best_score = 0
        for cat, score in scores.items():
            if score > best_score:
                best_score = score
                best_cat = cat
            elif score == best_score and score != 0:
                # tie detected
                best_cat = None
        return best_cat if best_cat is not None else self.unknown_label

    def predict(self, text: str) -> str:
        tokens = preprocess_text(text)
        return self.predict_from_tokens(tokens)

    def evaluate(self, dataset: List[Tuple[str, str]]) -> Dict[str, float]:
        """Return accuracy and per-class accuracy."""
        if not dataset:
            return {"accuracy": 0.0}
        correct = 0
        per_class = {}
        per_class_correct = {}
        for text, label in dataset:
            pred = self.predict(text)
            if label not in per_class:
                per_class[label] = 0
                per_class_correct[label] = 0
            per_class[label] += 1
            if pred == label:
                correct += 1
                per_class_correct[label] += 1
        accuracy = correct / len(dataset)
        per_class_acc = {
            c: (per_class_correct.get(c, 0) / n if n else 0.0)
            for c, n in per_class.items()
        }
        return {"accuracy": accuracy, **{f"acc_{c}": v for c, v in per_class_acc.items()}}
