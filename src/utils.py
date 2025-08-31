
from __future__ import annotations
import re
import csv
from typing import List, Tuple, Dict

WORD_RE = re.compile(r"[a-zA-Z']+")

def preprocess_text(text: str) -> List[str]:
    """Lowercase, keep alphabetic tokens and apostrophes, return tokens list."""
    if not isinstance(text, str):
        return []
    text = text.lower()
    return WORD_RE.findall(text)

def load_dataset(path: str) -> List[Tuple[str, str]]:
    """Load a CSV file with columns: text,category -> list of (text, label)."""
    rows: List[Tuple[str, str]] = []
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = (row.get('text') or '').strip()
            label = (row.get('category') or '').strip().lower()
            if text:
                rows.append((text, label))
    return rows

def save_results(path: str, rows: List[Dict[str, str]]) -> None:
    """Save a list of dictionaries with consistent keys to CSV."""
    if not rows:
        # create empty file with header
        with open(path, 'w', newline='', encoding='utf-8') as f:
            pass
        return
    fieldnames = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
