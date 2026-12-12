"""Evaluate the MAMS-ACSA models on the held-out test split."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import sklearn

from parse_semeval import MAMS_ASPECTS
from train_mams import MODEL_NAMES, OUTPUT_DIR, load_splits, predict, prepare_model_text


SENTIMENTS = ("positive", "neutral", "negative")
BASELINE = "baseline"
SYSTEM_NAMES = {BASELINE: "Constant baseline", **MODEL_NAMES}
SCORE_NAMES = {
    "aspect_micro_f1": "Aspect micro-F1",
    "aspect_macro_f1": "Aspect macro-F1",
    "sentiment_accuracy": "Sentiment accuracy",
    "sentiment_macro_f1": "Sentiment macro-F1",
    "pair_micro_f1": "Pair micro-F1",
    "mixed_f1": "Mixed-feedback F1",
    "exact_match": "Exact match",
}
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 176
INTERVAL = (2.5, 97.5)


def is_mixed(labels):
    """Mixed feedback: the pairs contain both a positive and a negative label."""
    return {"positive", "negative"} <= {label["sentiment"] for label in labels}


def load_models(audit):
    """Load both refitted models after checking that they match this dataset and scikit-learn."""
    report_path = OUTPUT_DIR / "training_run.json"
    if not report_path.exists():
        raise FileNotFoundError("Run training_and_fine_tuning.ipynb or train_mams.py first to train the models.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["splits"] != audit or report["scikit_learn_version"] != sklearn.__version__:
        raise ValueError("The dataset or scikit-learn version differs from the training run. Rerun train_mams.py.")
    return report, {variant: joblib.load(path) for variant, path in report["refitted_models"].items()}


def read_predictions(path, records):
    """Read exported predictions and line them up with the records by sentence ID."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    labels = {row["sentence_id"]: row["labels"] for row in rows}
    if len(labels) != len(rows) or set(labels) != {row["sentence_id"] for row in records}:
        raise ValueError(f"{path} does not cover the same sentence IDs as the annotated split.")
    return [labels[row["sentence_id"]] for row in records]


def predict_annotated_sentiments(bundle, records):
    """Predict a sentiment for every annotated aspect, skipping aspect detection."""
    features = bundle["vectorizer"].transform([prepare_model_text(row["text"]) for row in records])
    results = [{} for _ in records]
    for aspect in bundle["aspects"]:
        indices = [
            index for index, row in enumerate(records)
            if any(label["aspect"] == aspect for label in row["labels"])
        ]
        if indices:
            sentiments = bundle["sentiment_models"][aspect].predict(features[indices])
            for index, sentiment in zip(indices, sentiments, strict=True):
                results[index][aspect] = str(sentiment)
    return results


def fit_baseline(records):
    """Constant baseline: the most frequent aspects, each with its most frequent sentiment.

    The number of aspects is the one that gives the best pair micro-F1 on the records used for fitting.
    """
    counts = Counter((label["aspect"], label["sentiment"]) for row in records for label in row["labels"])
    sentiments = {aspect: max(SENTIMENTS, key=lambda sentiment: counts[aspect, sentiment]) for aspect in MAMS_ASPECTS}
    frequency = {aspect: sum(counts[aspect, sentiment] for sentiment in SENTIMENTS) for aspect in MAMS_ASPECTS}
    ranked = sorted(MAMS_ASPECTS, key=frequency.get, reverse=True)
    expected = sum(frequency.values())

    def pair_f1(size):
        matches = sum(counts[aspect, sentiments[aspect]] for aspect in ranked[:size])
        return 2 * matches / (size * len(records) + expected)

    return {"aspects": ranked[: max(range(1, len(ranked) + 1), key=pair_f1)], "sentiments": sentiments}


def predict_baseline(baseline, records):
    """Return the baseline's pairs and its sentiment for each annotated aspect."""
    pairs = [{"aspect": aspect, "sentiment": baseline["sentiments"][aspect]} for aspect in baseline["aspects"]]
    annotated = [{label["aspect"]: baseline["sentiments"][label["aspect"]] for label in row["labels"]} for row in records]
    return [pairs for _ in records], annotated


def count_outcomes(records, predictions, annotated_sentiments=None):
    """Count matches sentence by sentence. Every score is computed from the sums of these counts.

    The last axis of `aspects`, `pairs`, and `mixed` holds matches, predicted, and expected counts.
    `confusion` holds annotated sentiment by predicted sentiment for the annotated aspects. It stays at
    zero when `annotated_sentiments` is left out.
    """
    size = len(records)
    annotated_sentiments = annotated_sentiments or [None] * size
    counts = {
        "sentences": np.ones(size, dtype=int),
        "aspects": np.zeros((size, len(MAMS_ASPECTS), 3), dtype=int),
        "pairs": np.zeros((size, 3), dtype=int),
        "exact": np.zeros(size, dtype=int),
        "mixed": np.zeros((size, 3), dtype=int),
        "confusion": np.zeros((size, len(SENTIMENTS), len(SENTIMENTS)), dtype=int),
    }
    rows = zip(records, predictions, annotated_sentiments, strict=True)
    for index, (record, predicted, sentiments) in enumerate(rows):
        expected_pairs = {(label["aspect"], label["sentiment"]) for label in record["labels"]}
        predicted_pairs = {(label["aspect"], label["sentiment"]) for label in predicted}
        expected_aspects = {aspect for aspect, _ in expected_pairs}
        predicted_aspects = {aspect for aspect, _ in predicted_pairs}
        for column, aspect in enumerate(MAMS_ASPECTS):
            found, wanted = aspect in predicted_aspects, aspect in expected_aspects
            counts["aspects"][index, column] = found and wanted, found, wanted
        counts["pairs"][index] = len(expected_pairs & predicted_pairs), len(predicted_pairs), len(expected_pairs)
        counts["exact"][index] = expected_pairs == predicted_pairs
        found, wanted = is_mixed(predicted), is_mixed(record["labels"])
        counts["mixed"][index] = found and wanted, found, wanted
        for aspect, sentiment in expected_pairs if sentiments else ():
            counts["confusion"][index, SENTIMENTS.index(sentiment), SENTIMENTS.index(sentiments[aspect])] += 1
    return counts


def ratio(numerator, denominator):
    """Divide, returning 0 where the denominator is 0."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def precision_recall_f1(counts):
    """Precision, recall, and F1 from matches, predicted, and expected counts on the last axis."""
    matches, predicted, expected = counts[..., 0], counts[..., 1], counts[..., 2]
    return ratio(matches, predicted), ratio(matches, expected), ratio(2 * matches, predicted + expected)


def sentiment_precision_recall_f1(confusion):
    """Per-sentiment precision, recall, and F1 from an annotated-by-predicted confusion matrix."""
    correct = np.diagonal(confusion, axis1=-2, axis2=-1)
    predicted, expected = confusion.sum(axis=-2), confusion.sum(axis=-1)
    return ratio(correct, predicted), ratio(correct, expected), ratio(2 * correct, predicted + expected)


def headline_scores(totals):
    """Compute the summary scores from summed counts. A leading axis of resamples is allowed."""
    confusion = totals["confusion"]
    correct = np.diagonal(confusion, axis1=-2, axis2=-1).sum(axis=-1)
    return {
        "aspect_micro_f1": precision_recall_f1(totals["aspects"].sum(axis=-2))[2],
        "aspect_macro_f1": precision_recall_f1(totals["aspects"])[2].mean(axis=-1),
        "sentiment_accuracy": ratio(correct, confusion.sum(axis=(-2, -1))),
        "sentiment_macro_f1": sentiment_precision_recall_f1(confusion)[2].mean(axis=-1),
        "pair_micro_f1": precision_recall_f1(totals["pairs"])[2],
        "mixed_f1": precision_recall_f1(totals["mixed"])[2],
        "exact_match": ratio(totals["exact"], totals["sentences"]),
    }


def bootstrap_scores(counts, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Recompute the summary scores on test sets resampled sentence by sentence with replacement.

    The same seed draws the same resamples for every system, so their scores can be compared in pairs.
    """
    size = len(counts["sentences"])
    draws = np.random.default_rng(seed).multinomial(size, np.full(size, 1 / size), size=resamples)
    return headline_scores({name: np.tensordot(draws, values, axes=1) for name, values in counts.items()})


def interval(samples):
    """95% percentile interval of bootstrap samples."""
    low, high = np.percentile(samples, INTERVAL)
    return [float(low), float(high)]


def summarize(counts):
    """Build the full score report for one system from its per-sentence counts."""
    totals = {name: values.sum(axis=0) for name, values in counts.items()}
    report = {
        "sentences": int(totals["sentences"]),
        "scores": {name: float(value) for name, value in total_scores(counts).items()},
        "intervals": {name: interval(samples) for name, samples in bootstrap_scores(counts).items()},
    }
    for name in ("pairs", "mixed"):
        precision, recall, f1 = precision_recall_f1(totals[name])
        matches, predicted, expected = (int(value) for value in totals[name])
        report[name] = {
            "precision": float(precision), "recall": float(recall), "f1": float(f1),
            "matches": matches, "predicted": predicted, "expected": expected,
        }
    aspect_precision, aspect_recall, aspect_f1 = precision_recall_f1(totals["aspects"])
    report["aspects"] = {
        aspect: {
            "precision": float(aspect_precision[column]), "recall": float(aspect_recall[column]),
            "f1": float(aspect_f1[column]), "matches": int(totals["aspects"][column, 0]),
            "predicted": int(totals["aspects"][column, 1]), "expected": int(totals["aspects"][column, 2]),
        }
        for column, aspect in enumerate(MAMS_ASPECTS)
    }
    confusion = totals["confusion"]
    precision, recall, f1 = sentiment_precision_recall_f1(confusion)
    report["sentiments"] = {
        sentiment: {
            "precision": float(precision[column]), "recall": float(recall[column]), "f1": float(f1[column]),
            "matches": int(confusion[column, column]), "predicted": int(confusion[:, column].sum()),
            "expected": int(confusion[column].sum()),
        }
        for column, sentiment in enumerate(SENTIMENTS)
    }
    report["sentiment_confusion"] = confusion.tolist()
    return report


def total_scores(counts):
    """Compute the summary scores of one system from its per-sentence counts."""
    return headline_scores({name: values.sum(axis=0) for name, values in counts.items()})


def compare(counts, other_counts):
    """Compare two systems score by score on the same bootstrap resamples (a paired bootstrap)."""
    scores, other_scores = total_scores(counts), total_scores(other_counts)
    resampled, other_resampled = bootstrap_scores(counts), bootstrap_scores(other_counts)
    comparison = {}
    for name in scores:
        differences = resampled[name] - other_resampled[name]
        comparison[name] = {
            "difference": float(scores[name] - other_scores[name]),
            "interval": interval(differences),
            "share_above_zero": float((differences > 0).mean()),
        }
    return comparison


def sentiment_accuracy_by_aspect(records, annotated_sentiments):
    """Sentiment accuracy on the annotated aspects, split by aspect."""
    correct, expected = Counter(), Counter()
    for record, sentiments in zip(records, annotated_sentiments, strict=True):
        for label in record["labels"]:
            expected[label["aspect"]] += 1
            correct[label["aspect"]] += sentiments[label["aspect"]] == label["sentiment"]
    return {
        aspect: {"accuracy": correct[aspect] / expected[aspect] if expected[aspect] else 0.0,
                 "matches": correct[aspect], "expected": expected[aspect]}
        for aspect in MAMS_ASPECTS
    }


def compare_pairs(record, predicted):
    """Sort one sentence's aspects into correct, wrong sentiment, missed, and extra."""
    expected = {label["aspect"]: label["sentiment"] for label in record["labels"]}
    found = {label["aspect"]: label["sentiment"] for label in predicted}
    return {
        "correct": [aspect for aspect in expected if found.get(aspect) == expected[aspect]],
        "wrong_sentiment": [aspect for aspect in expected if aspect in found and found[aspect] != expected[aspect]],
        "missed": [aspect for aspect in expected if aspect not in found],
        "extra": [aspect for aspect in found if aspect not in expected],
    }


def count_pair_outcomes(records, predictions):
    """Count correct, wrong-sentiment, missed, and extra aspects over all sentences."""
    outcomes = Counter()
    for record, predicted in zip(records, predictions, strict=True):
        outcomes.update({name: len(aspects) for name, aspects in compare_pairs(record, predicted).items()})
    return outcomes


def evaluate(splits, audit):
    """Score the constant baseline and both refitted models on the test split.

    Return the score report, the per-sentence counts, the predictions, and the models. Each system's
    predictions are its pairs and its sentiment for every annotated aspect.
    """
    training_run, models = load_models(audit)
    records = splits["test"]
    texts = [row["text"] for row in records]
    baseline = fit_baseline(splits["train"] + splits["val"])
    predictions = {BASELINE: predict_baseline(baseline, records)}
    for variant, bundle in models.items():
        predictions[variant] = predict(bundle, texts), predict_annotated_sentiments(bundle, records)
    counts = {system: count_outcomes(records, pairs, annotated) for system, (pairs, annotated) in predictions.items()}
    selected = training_run["selected_variant"]
    other = next(variant for variant in models if variant != selected)
    report = {
        "split": "test",
        "selected_variant": selected,
        "other_variant": other,
        "validation_pair_micro_f1": training_run["validation_pair_micro_f1"],
        "baseline": baseline,
        "systems": {system: summarize(values) for system, values in counts.items()},
        "selected_minus_baseline": compare(counts[selected], counts[BASELINE]),
        "selected_minus_other": compare(counts[selected], counts[other]),
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "interval": list(INTERVAL)},
        "scikit_learn_version": sklearn.__version__,
    }
    return report, counts, predictions, models


def write_outputs(report, records, predictions):
    """Save the test predictions and the score report next to the validation files."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT_DIR) as staging:
        staging = Path(staging)
        for variant in MODEL_NAMES:
            path = staging / f"test_{variant}.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for row, labels in zip(records, predictions[variant][0], strict=True):
                    stream.write(json.dumps({"sentence_id": row["sentence_id"], "labels": labels}) + "\n")
            path.replace(OUTPUT_DIR / path.name)
        summary = staging / "evaluation.json"
        summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        summary.replace(OUTPUT_DIR / summary.name)


def main():
    splits, audit = load_splits()
    report, _, predictions, _ = evaluate(splits, audit)
    write_outputs(report, splits["test"], predictions)
    print(f"Test split — {len(splits['test']):,} sentences")
    print(f"{'':20}" + "".join(f"{name:>22}" for name in SYSTEM_NAMES.values()))
    for score, name in SCORE_NAMES.items():
        print(f"{name:20}" + "".join(f"{report['systems'][system]['scores'][score]:>22.4f}" for system in SYSTEM_NAMES))
    print(f"Scores saved to {OUTPUT_DIR / 'evaluation.json'}.")


if __name__ == "__main__":
    main()
