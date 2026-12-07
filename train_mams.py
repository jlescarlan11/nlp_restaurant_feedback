"""Train the two MAMS-ACSA baselines and export validation predictions."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unicodedata import normalize

import joblib
import sklearn
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from parse_semeval import MAMS_ASPECTS, MAMS_SPLITS, parse_restaurants


RAW_DIR = Path("data/raw/mams-acsa")
OUTPUT_DIR = Path("data/processed/mams-acsa")
MODEL_DIR = Path("data/models")
FEATURES = {"unigram": (1, 1), "unigram_bigram": (1, 2)}
MODEL_NAMES = {"unigram": "Unigrams", "unigram_bigram": "Unigrams and bigrams"}
TFIDF_FEATURE_LIMIT = 10_000
ASPECT_THRESHOLD = 0.5
NEGATIVE_CONTRACTION = re.compile(r"\b([a-z]+)n't\b")
NEGATION_STEMS = {"ca": "can", "wo": "will", "sha": "shall", "ai": "is"}


def normalize_text(text):
    return " ".join(normalize("NFKC", text).split())



def prepare_model_text(text):
    normalized = normalize_text(text).lower().replace("’", "'")
    return NEGATIVE_CONTRACTION.sub(
        lambda match: NEGATION_STEMS.get(match[1], match[1]) + " not", normalized
    )


def load_splits():
    splits, audit = {}, {}
    earlier_texts = set()
    for split in MAMS_SPLITS:
        path = RAW_DIR / f"{split}.xml"
        records = parse_restaurants(path, mams_split=split)
        texts = {normalize_text(row["text"]).casefold() for row in records}
        duplicates = len(records) - len(texts)
        overlap = len(texts & earlier_texts)
        if duplicates or overlap:
            raise ValueError(f"{path}: {duplicates} duplicates and {overlap} earlier-split matches")
        earlier_texts.update(texts)
        polarities = Counter(label["sentiment"] for row in records for label in row["labels"])
        audit[split] = {
            "sentences": len(records),
            "aspect_sentiment_pairs": sum(polarities.values()),
            "sentiment_counts": dict(polarities),
            "missing_text": 0,
            "invalid_labels": 0,
            "duplicates": duplicates,
            "cross_split_matches": overlap,
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
        splits[split] = records
    return splits, audit


def fit_model(records, variant):
    vectorizer = TfidfVectorizer(ngram_range=FEATURES[variant], max_features=TFIDF_FEATURE_LIMIT)
    features = vectorizer.fit_transform([prepare_model_text(row["text"]) for row in records])
    labels = [{label["aspect"]: label["sentiment"] for label in row["labels"]} for row in records]
    classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, class_weight="balanced")
    detectors = OneVsRestClassifier(classifier).fit(
        features, [[aspect in row for aspect in MAMS_ASPECTS] for row in labels]
    )
    sentiment_models = {}
    for aspect in MAMS_ASPECTS:
        indices = [index for index, row in enumerate(labels) if aspect in row]
        sentiment_models[aspect] = clone(classifier).fit(
            features[indices], [labels[index][aspect] for index in indices]
        )
    return {
        "variant": variant,
        "vectorizer": vectorizer,
        "detectors": detectors,
        "sentiment_models": sentiment_models,
        "aspects": MAMS_ASPECTS,
    }


def predict(bundle, sentences):
    """Return a list of predicted aspect–sentiment pairs for each sentence."""
    if not sentences:
        return []
    features = bundle["vectorizer"].transform([prepare_model_text(text) for text in sentences])
    has_features = features.getnnz(axis=1) > 0
    probabilities = bundle["detectors"].predict_proba(features)
    results = [[] for _ in sentences]
    for column, aspect in enumerate(bundle["aspects"]):
        indices = [
            index for index, score in enumerate(probabilities[:, column])
            if has_features[index] and score >= ASPECT_THRESHOLD
        ]
        if indices:
            sentiments = bundle["sentiment_models"][aspect].predict(features[indices])
            for index, sentiment in zip(indices, sentiments, strict=True):
                results[index].append({"aspect": aspect, "sentiment": str(sentiment)})
    return results


def pair_micro_f1(records, predictions):
    matches = total = 0
    for record, predicted in zip(records, predictions, strict=True):
        expected_pairs = {(label["aspect"], label["sentiment"]) for label in record["labels"]}
        predicted_pairs = {(label["aspect"], label["sentiment"]) for label in predicted}
        matches += len(expected_pairs & predicted_pairs)
        total += len(expected_pairs) + len(predicted_pairs)
    return 2 * matches / total if total else 0.0


def train_candidates(train, validation, audit):
    """Fit both candidates on training and export their validation predictions."""
    validation_texts = [row["text"] for row in validation]
    scores = {}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT_DIR) as staging:
        staging = Path(staging)
        for variant in FEATURES:
            candidate = fit_model(train, variant)
            predictions = predict(candidate, validation_texts)
            scores[variant] = pair_micro_f1(validation, predictions)
            path = staging / f"validation_{variant}.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for row, labels in zip(validation, predictions, strict=True):
                    stream.write(json.dumps({"sentence_id": row["sentence_id"], "labels": labels}) + "\n")
            print(f"{MODEL_NAMES[variant]} — validation pair micro-F1 {scores[variant]:.4f}", flush=True)

        report = {
            "splits": audit,
            "validation_pair_micro_f1": scores,
            "scikit_learn_version": sklearn.__version__,
        }
        validation_report = staging / "validation_scores.json"
        validation_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for variant in FEATURES:
            filename = f"validation_{variant}.jsonl"
            (staging / filename).replace(OUTPUT_DIR / filename)
        validation_report.replace(OUTPUT_DIR / validation_report.name)
    return scores


def refit_models(train, validation, audit):
    """Select using the saved validation scores and refit on training plus validation."""
    report_path = OUTPUT_DIR / "validation_scores.json"
    if not report_path.exists():
        raise FileNotFoundError("Run training_and_fine_tuning.ipynb first to generate the validation scores.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["splits"] != audit or report["scikit_learn_version"] != sklearn.__version__:
        raise ValueError("The dataset or scikit-learn version differs from the modeling run. Rerun training_and_fine_tuning.ipynb.")
    scores = report["validation_pair_micro_f1"]
    winner = max(FEATURES, key=scores.__getitem__)
    combined = train + validation
    models = {}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL_DIR) as staging:
        staging = Path(staging)
        for variant in FEATURES:
            filename = "mams_acsa.joblib" if variant == winner else f"mams_acsa_{variant}.joblib"
            joblib.dump(fit_model(combined, variant), staging / filename, compress=3)
            models[variant] = str(MODEL_DIR / filename)
        for model in models.values():
            destination = Path(model)
            (staging / destination.name).replace(destination)

    report.update(selected_variant=winner, refitted_models=models)
    with TemporaryDirectory(dir=OUTPUT_DIR) as staging:
        summary = Path(staging) / "training_run.json"
        summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        summary.replace(OUTPUT_DIR / summary.name)
    return report


def main():
    splits, audit = load_splits()
    train, validation = splits["train"], splits["val"]
    train_candidates(train, validation, audit)
    report = refit_models(train, validation, audit)
    winner = report["selected_variant"]
    print(f"Selected {winner}. Model saved to {report['refitted_models'][winner]}.")


if __name__ == "__main__":
    main()
