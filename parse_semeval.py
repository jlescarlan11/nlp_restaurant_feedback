"""Convert SemEval-2014 restaurant category annotations to sentence-level JSONL."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree


ASPECTS = {"food", "service", "price", "ambience", "anecdotes/miscellaneous"}
SENTIMENTS = {"positive", "negative", "neutral", "conflict"}


def parse_restaurants(path: Path) -> list[dict]:
    root = ElementTree.parse(path).getroot()
    if root.tag != "sentences":
        raise ValueError(f"Expected a <sentences> root, got <{root.tag}>.")

    records = []
    for position, sentence in enumerate(root.findall("sentence"), start=1):
        sentence_id = sentence.get("id")
        if not sentence_id or not sentence_id.strip():
            raise ValueError(f"Sentence {position} has no ID.")
        text = sentence.findtext("text")
        if not text or not text.strip():
            raise ValueError(f"Sentence {sentence_id!r} has no review text.")

        labels = []
        for annotation in sentence.findall("aspectCategories/aspectCategory"):
            aspect = annotation.get("category")
            sentiment = annotation.get("polarity")
            if aspect not in ASPECTS or sentiment not in SENTIMENTS:
                raise ValueError(
                    f"Sentence {sentence_id!r} has an invalid category/polarity pair "
                    f"({aspect!r}, {sentiment!r})."
                )
            labels.append({"aspect": aspect, "sentiment": sentiment})
        records.append({"sentence_id": sentence_id, "text": text, "labels": labels})

    if not records:
        raise ValueError("The file contains no <sentence> records.")
    if not any(record["labels"] for record in records):
        raise ValueError("The file contains no aspect category annotations.")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path, help="Restaurant training or gold test XML")
    args = parser.parse_args()
    try:
        records = parse_restaurants(args.xml)
    except (OSError, ElementTree.ParseError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {args.xml}: {error}\n")

    for record in records:
        print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
