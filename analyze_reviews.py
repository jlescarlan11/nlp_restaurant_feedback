"""Analyze restaurant reviews sentence by sentence with the trained MAMS-ACSA model."""

from collections import Counter
import re

import train_mams
from evaluate_mams import SENTIMENTS, load_models
from parse_semeval import MAMS_ASPECTS
from train_mams import ASPECT_THRESHOLD, load_splits, prepare_model_text


SENTENCE_BREAK = re.compile(r"""(?<=[.!?])["'”’)\]]*\s+""")
TITLES = {"mr", "mrs", "ms", "dr", "st", "vs", "e.g", "i.e"}
ABBREVIATIONS = {"etc", "a.m", "p.m"}
SURE_ASPECT, SURE_SENTIMENT = 0.6, 0.5


def load_selected_model():
    """Load the selected model. Train it first if this machine has no matching trained model."""
    audit = load_splits()[1]
    try:
        training_run, models = load_models(audit)
    except (FileNotFoundError, ValueError):
        train_mams.main()
        training_run, models = load_models(audit)
    return models[training_run["selected_variant"]], training_run


def split_sentences(review):
    """Split a review into sentences, the unit the model was trained on.

    A line break, an exclamation mark, or a question mark always ends a sentence. A period after a title such as
    "Dr." never does. An ellipsis or an abbreviation such as "p.m." ends a sentence only when a capital letter
    follows.
    """
    sentences = []
    for line in review.splitlines():
        line = " ".join(line.split())
        start = 0
        for match in SENTENCE_BREAK.finditer(line):
            head = line[start:match.start()]
            if head.endswith("."):
                last_word = head.rsplit(" ", 1)[-1].lower().strip("\"'“”‘’()[]").rstrip(".")
                may_continue = head.endswith("..") or last_word in ABBREVIATIONS
                if last_word in TITLES or (may_continue and not line[match.end()].isupper()):
                    continue
            sentences.append(line[start:match.end()].strip())
            start = match.end()
        sentences.append(line[start:])
    return [sentence for sentence in sentences if any(character.isalnum() for character in sentence)]


def analyze_sentences(bundle, sentences):
    """Predict aspect–sentiment pairs like `train_mams.predict`, adding the model's confidence in each."""
    if not sentences:
        return []
    features = bundle["vectorizer"].transform([prepare_model_text(text) for text in sentences])
    has_features = features.getnnz(axis=1) > 0
    aspect_scores = bundle["detectors"].predict_proba(features)
    results = [[] for _ in sentences]
    for column, aspect in enumerate(bundle["aspects"]):
        indices = [
            index for index, score in enumerate(aspect_scores[:, column])
            if has_features[index] and score >= ASPECT_THRESHOLD
        ]
        if indices:
            model = bundle["sentiment_models"][aspect]
            for index, scores in zip(indices, model.predict_proba(features[indices]), strict=True):
                results[index].append({
                    "aspect": aspect,
                    "sentiment": str(model.classes_[scores.argmax()]),
                    "aspect_confidence": float(aspect_scores[index, column]),
                    "sentiment_confidence": float(scores.max()),
                })
    return results


def is_unsure(label):
    """Flag a pair whose aspect got under 60% probability or whose sentiment got under 50%."""
    return label["aspect_confidence"] < SURE_ASPECT or label["sentiment_confidence"] < SURE_SENTIMENT


def analyze_reviews(bundle, reviews, max_sentences=None):
    """Split each review into sentences and analyze them. Return one list of sentence results per review.

    With `max_sentences`, stop before the review that would take the total past that number. The result is then
    shorter than `reviews`.
    """
    sentences, total = [], 0
    for review in reviews:
        found = split_sentences(review)
        if max_sentences is not None and total + len(found) > max_sentences:
            break
        sentences.append(found)
        total += len(found)
    labels = iter(analyze_sentences(bundle, [sentence for review in sentences for sentence in review]))
    return [[{"sentence": sentence, "labels": next(labels)} for sentence in review] for review in sentences]


def explain(bundle, sentence, aspect, sentiment, count=4):
    """List the words and phrases that pushed the model most toward an aspect and toward its sentiment.

    Each score is the TF-IDF value of the word or phrase times its logistic regression weight.
    """
    features = bundle["vectorizer"].transform([prepare_model_text(sentence)])
    terms = bundle["vectorizer"].get_feature_names_out()
    detector = bundle["detectors"].estimators_[bundle["aspects"].index(aspect)]
    model = bundle["sentiment_models"][aspect]
    weights = {"aspect": detector.coef_[0], "sentiment": model.coef_[list(model.classes_).index(sentiment)]}
    explanation = {}
    for name, values in weights.items():
        scores = [(str(terms[column]), float(value * values[column])) for column, value in zip(features.indices, features.data)]
        explanation[name] = [item for item in sorted(scores, key=lambda item: -item[1])[:count] if item[1] > 0]
    return explanation


def count_sentiments(results):
    """Count the predicted sentiments of each aspect across analyzed sentences."""
    counts = {aspect: Counter() for aspect in MAMS_ASPECTS}
    for result in results:
        for label in result["labels"]:
            counts[label["aspect"]][label["sentiment"]] += 1
    return {aspect: {sentiment: counts[aspect][sentiment] for sentiment in SENTIMENTS} for aspect in MAMS_ASPECTS}
