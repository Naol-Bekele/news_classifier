
# 📰 News Article Classifier (Phase 1: Pure Python)

A simple **rule-based** news classifier built with **pure Python** to demonstrate solid fundamentals (functions, OOP, file I/O, CLI).  


## Features
- Keyword-based classification for categories (sports, politics, technology, entertainment, business, health)
- Clean text preprocessing (lowercasing, token filtering)
- Accuracy reporting (+ per-class accuracy)
- CLI interface
- Small unit tests

## Project Structure
```
news_classifier/
│── data/
│   └── articles.csv
│── src/
│   ├── classifier.py
│   └── utils.py
│── tests/
│   └── test_classifier.py
│── results/
│   └── (output files will be written here)
│── main.py
│── README.md
```

## Getting Started
1. Ensure you have Python 3.9+ installed.
2. Run the classifier on the sample dataset:
```bash
python main.py --input data/articles.csv --output results/output.csv
```
3. Inspect the printed accuracy and open `results/output.csv` to see predictions.

## Next Steps (Phase 2)
- Replace rule-based logic with **scikit-learn** (Naive Bayes / Logistic Regression).
- Add **pandas** for data handling.
- Plot confusion matrix with **matplotlib**.
- Optional: build a simple **FastAPI** endpoint for predictions.
