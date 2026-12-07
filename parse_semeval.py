"""Convert SemEval-2014 or MAMS-ACSA restaurant XML to sentence-level JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree


ASPECTS = {"food", "service", "price", "ambience", "anecdotes/miscellaneous"}
SENTIMENTS = {"positive", "negative", "neutral", "conflict"}
MAMS_ASPECTS = ("food", "service", "staff", "price", "ambience", "menu", "place", "miscellaneous")
MAMS_SENTIMENTS = {"positive", "negative", "neutral"}
MAMS_SPLITS = ("train", "val", "test")


def parse_restaurants(path: Path, *, mams_split: str | None = None) -> list[dict]:
    is_mams = mams_split is not None
    if is_mams and mams_split not in MAMS_SPLITS:
        raise ValueError(f"Invalid MAMS split {mams_split!r}. Use train, val, or test.")
    aspects = MAMS_ASPECTS if is_mams else ASPECTS
    sentiments = MAMS_SENTIMENTS if is_mams else SENTIMENTS

    root = ElementTree.parse(path).getroot()
    if root.tag != "sentences":
        raise ValueError(f"Expected a <sentences> root, got <{root.tag}>.")

    records = []
    for position, sentence in enumerate(root.findall("sentence"), start=1):
        sentence_id = f"mams-acsa:{mams_split}:{position}" if is_mams else sentence.get("id")
        if not sentence_id or not sentence_id.strip():
            raise ValueError(f"Sentence {position} has no ID.")
        text = sentence.findtext("text")
        if not text or not text.strip():
            raise ValueError(f"Sentence {sentence_id!r} has no review text.")

        labels = []
        seen_aspects = set()
        for annotation in sentence.findall("aspectCategories/aspectCategory"):
            aspect = annotation.get("category")
            sentiment = annotation.get("polarity")
            if aspect not in aspects or sentiment not in sentiments:
                raise ValueError(
                    f"Sentence {sentence_id!r} has an invalid category/polarity pair "
                    f"({aspect!r}, {sentiment!r})."
                )
            if is_mams and aspect in seen_aspects:
                raise ValueError(f"Sentence {sentence_id!r} repeats aspect {aspect!r}.")
            seen_aspects.add(aspect)
            labels.append({"aspect": aspect, "sentiment": sentiment})
        if is_mams and not labels:
            raise ValueError(f"Sentence {sentence_id!r} has no aspect category annotations.")
        records.append({"sentence_id": sentence_id, "text": text, "labels": labels})

    if not records:
        raise ValueError("The file contains no <sentence> records.")
    if not any(record["labels"] for record in records):
        raise ValueError("The file contains no aspect category annotations.")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path, help="Restaurant dataset XML")
    parser.add_argument("--mams-split", choices=MAMS_SPLITS, help="Parse a MAMS-ACSA split")
    args = parser.parse_args()
    try:
        records = parse_restaurants(args.xml, mams_split=args.mams_split)
    except (OSError, ElementTree.ParseError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {args.xml}: {error}\n")

    for record in records:
        print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
