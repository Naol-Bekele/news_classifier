import unittest
import sys
import os

# Add the src directory to the path so we can import the modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.classifier import RuleBasedClassifier
from src.utils import preprocess_text


class TestNewsClassifier(unittest.TestCase):
    def test_preprocess_text(self):
        self.assertEqual(preprocess_text("Hello, World!"), ["hello", "world"])

    def test_classifier_basic(self):
        clf = RuleBasedClassifier(
            keywords={"sports": ["goal", "match"], "politics": ["vote", "election"]}
        )

        # Test sports prediction
        pred = clf.predict("The player scored a goal in the match")
        self.assertEqual(pred, "sports")

        # Test politics prediction
        pred = clf.predict("Citizens will vote in the election")
        self.assertEqual(pred, "politics")

        # Test unknown prediction
        pred = clf.predict("This is about cooking recipes")
        self.assertEqual(pred, "unknown")


if __name__ == "__main__":
    unittest.main()
