"""Analyze restaurant reviews sentence by sentence with the trained MAMS-ACSA model."""

from itertools import islice
import re

import train_mams
from evaluate_mams import load_models
from train_mams import ASPECT_THRESHOLD, load_splits, prepare_model_text


SENTENCE_END = re.compile(r"""(?<=[.!?…])["'”’)\]]*(?:\s+|(?=\S))""")
WEB_ADDRESS = re.compile(r"://|www\.|@")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "st", "vs", "e.g", "i.e"}
ABBREVIATIONS = {"etc", "a.m", "p.m", "approx", "min", "mins", "hr", "hrs", "jr", "sr"}
WORD_WINDOW = 60  # The splitter reads at most this many characters of the word on each side of a mark.
LINE = re.compile(r"[^\n\r\v\f\x1c-\x1e\x85\u2028\u2029]+")  # The characters that `str.splitlines` breaks at.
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

    A line break always ends a sentence. So does a period, an exclamation mark, or a question mark that a space
    follows, with these exceptions for the period: after a title such as "Dr." and in "No. 5" it never ends a
    sentence, and after an ellipsis or an abbreviation such as "p.m." it does so only when a capital letter follows.

    People also leave the space out, as in "Great food!Terrible service." There the mark ends a sentence only when
    a capital letter follows it. A period must also follow a lowercase letter, and the word must not be a web or
    email address, which keeps "U.S.A", "3.5", and "www.Example.com" whole.

    These are rules of thumb. The lists of titles and abbreviations are short, so an unusual abbreviation can still
    end a sentence early. Each mark is judged from the characters next to it and at most WORD_WINDOW characters of
    its word, so the time grows in step with the length of the text.
    """
    return list(iter_sentences(review))


def iter_sentences(review):
    """Yield the sentences of a review one at a time, by the rules of `split_sentences`.

    The review is read in place, so a caller that needs only the first few sentences can stop early and the rest
    of the review is neither copied nor split.
    """
    for found in LINE.finditer(review):
        start, line_end = found.span()
        for match in SENTENCE_END.finditer(review, start, line_end):
            end, resume = match.start(), match.end()  # The mark is the character before `end`.
            period, following = review[end - 1] in ".…", review[resume:min(resume + 1, line_end)]
            spaced = review[resume - 1].isspace()
            if not spaced and not following.isupper():
                continue
            if period or not spaced:
                before = review[max(start, end - WORD_WINDOW):end].split()[-1]  # The word up to and including the mark.
            if not spaced:
                word = before + review[end:min(resume + WORD_WINDOW, line_end)].split(None, 1)[0]
                after_capital_or_digit = period and not before.rstrip(".…")[-1:].islower()
                if after_capital_or_digit or WEB_ADDRESS.search(word):
                    continue
            if period:
                last_word = before.lower().strip("\"'“”‘’()[]").rstrip(".…")
                may_continue = before.endswith(("..", "…")) or last_word in ABBREVIATIONS
                numbered = last_word == "no" and following.isdigit()
                if last_word in TITLES or numbered or (may_continue and not following.isupper()):
                    continue
            sentence = " ".join(review[start:resume].split())
            start = resume
            if any(character.isalnum() for character in sentence):
                yield sentence
        sentence = " ".join(review[start:line_end].split())
        if any(character.isalnum() for character in sentence):
            yield sentence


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
    shorter than `reviews`. Splitting stops one sentence past the limit, so an oversized review is not split in full.
    """
    sentences, total = [], 0
    for review in reviews:
        if max_sentences is None:
            found = split_sentences(review)
        else:
            found = list(islice(iter_sentences(review), max_sentences - total + 1))
            if total + len(found) > max_sentences:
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
