import unittest
from unittest.mock import Mock

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from parse_semeval import MAMS_ASPECTS
from train_mams import fit_model, predict


class ModelingTests(unittest.TestCase):
    def test_preserves_negation_in_training_and_prediction(self):
        records = [
            {"text": f"{aspect} {sentiment} experience", "labels": [
                {"aspect": aspect, "sentiment": sentiment},
            ]}
            for aspect in MAMS_ASPECTS
            for sentiment in ("positive", "neutral", "negative")
        ]
        examples = ["I can recommend the food.", "I can't recommend the food.",
                    "I can’t recommend the food."]
        records.extend([
            {"text": examples[0], "labels": [{"aspect": "food", "sentiment": "positive"}]},
            {"text": examples[1], "labels": [{"aspect": "food", "sentiment": "negative"}]},
        ])
        fitted = fit_model(records, "unigram_bigram")
        vocabulary = fitted["vectorizer"].vocabulary_
        self.assertIn("not", vocabulary)

        detector = Mock()
        detector.predict_proba.side_effect = lambda features: (
            features[:, vocabulary["not"]].toarray() > 0
        ).astype(float)
        negative = {"aspect": "food", "sentiment": "negative"}
        bundle = {
            "aspects": ("food",),
            "vectorizer": fitted["vectorizer"],
            "detectors": detector,
            "sentiment_models": {"food": Mock(predict=Mock(return_value=["negative", "negative"]))},
        }
        self.assertEqual(predict(bundle, examples), [[], [negative], [negative]])

    def test_returns_no_pairs_when_input_has_no_known_features(self):
        detector = Mock()
        detector.predict_proba.side_effect = lambda features: np.ones((features.shape[0], 1))
        sentiment = Mock()
        sentiment.predict.side_effect = lambda features: ["neutral"] * features.shape[0]
        bundle = {
            "aspects": ("food",),
            "vectorizer": TfidfVectorizer().fit(["good food"]),
            "detectors": detector,
            "sentiment_models": {"food": sentiment},
        }
        self.assertEqual(
            predict(bundle, ["", "...", "good food", "qzmxz"]),
            [[], [], [{"aspect": "food", "sentiment": "neutral"}], []],
        )
