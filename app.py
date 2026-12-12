"""Demo app: read restaurant reviews by aspect with the selected MAMS-ACSA model.

Start it from the project folder with `streamlit run app.py`.
"""

from collections import Counter
import csv
import hashlib
from html import escape
import json
import os
from pathlib import Path
from random import Random
import re

import pandas as pd
import streamlit as st

from analyze_reviews import analyze_reviews, analyze_sentences, explain, is_unsure, load_selected_model
from evaluate_mams import SENTIMENTS, compare_pairs, evaluate, is_mixed
from parse_semeval import MAMS_ASPECTS
from train_mams import load_splits


APP_DIR = Path(__file__).resolve().parent
SAMPLE_FILE = APP_DIR / "demo" / "sample_reviews.csv"
MAX_REVIEWS = 2000
MAX_SENTENCES = 20_000
MAX_SENTENCES_IN_ONE_REVIEW = 200
MAX_COLUMNS = 200
MAX_UPLOAD_MB = 20
LINE_END = re.compile(rb"\r\n?|\n")
ROW_CONTENT = re.compile(rb'[^\s,"]')
UTF8_MARK, UTF16_MARKS = b"\xef\xbb\xbf", (b"\xff\xfe", b"\xfe\xff")
MARKS = {"positive": "▲", "neutral": "●", "negative": "▼"}
NO_ASPECT = '<span class="quiet">No aspect found</span>'
TABLE_COLUMNS = ("Review", "Aspect", "Sentiment", "Unsure", "Sentence")
LABEL_COLUMNS = ("Review", "Sentence", "Aspect", "Sentiment", "Unsure", "Aspect confidence", "Sentiment confidence")
EXAMPLES = {
    "A dinner with praise and complaints": (
        "We waited almost forty minutes for a table even with a reservation, and the hostess never apologized. "
        "Once we sat down, our waiter was friendly and knew the menu well. "
        "The grilled pork belly was tender and full of flavor, but the garlic rice came out cold. "
        "Prices are a bit high for the portion sizes. "
        "The place itself is lovely, with soft lighting and a view of the harbor."
    ),
    "A happy regular": (
        "This is our favorite spot for Sunday lunch. "
        "The staff always remember our order and the service is quick. "
        "The seafood pasta is fresh and generous, and the desserts are worth saving room for. "
        "Great value for the price."
    ),
    "An angry complaint": (
        "The waiter ignored us for twenty minutes and then got our order wrong. "
        "My steak was overcooked and the soup was cold. "
        "When we complained, the manager just shrugged. "
        "Too expensive for food this bad."
    ),
    "One sentence, two opinions": "The food was great but the service was terrible.",
    "Sarcasm, which the model misses": (
        "Oh great, another forty-minute wait for a table. At least the bread was free."
    ),
}
SCORES = {
    "aspect_micro_f1": ("Finds the aspects a sentence talks about", "F1"),
    "sentiment_accuracy": ("Picks the right sentiment when told the aspect", "accuracy"),
    "pair_micro_f1": ("Gets the aspect and its sentiment both right", "F1"),
    "exact_match": ("Gets every label in a sentence right", "share of sentences"),
    "mixed_f1": ("Flags a sentence that holds praise and a complaint", "F1"),
}
TEST_FILTERS = {
    "Any sentence": lambda result: True,
    "Every label right": lambda result: not (result["wrong_sentiment"] or result["missed"] or result["extra"]),
    "At least one mistake": lambda result: bool(result["wrong_sentiment"] or result["missed"] or result["extra"]),
}
STYLE = """
<style>
.stMainBlockContainer { padding-top: 3.2rem; }
.sentence { display: grid; grid-template-columns: 2.1rem 1fr; column-gap: .7rem; padding: .85rem 0;
  border-top: 1px solid #e2e2e2; }
.sentence:first-child { border-top: 0; padding-top: .2rem; }
.number { display: inline-grid; place-items: center; width: 1.7rem; height: 1.7rem; border-radius: 50%;
  background: #1a1a1a; color: #fff; font-size: .85rem; font-weight: 600; }
.said { margin: 0; font-family: "Iowan Old Style", "Palatino Linotype", Palatino, "Book Antiqua", Georgia, serif;
  font-size: 1.22rem; line-height: 1.5; color: #1a1a1a; }
.tags { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem .45rem; margin-top: .45rem; }
.tag { display: inline-flex; align-items: baseline; gap: .38rem; padding: .16rem .7rem; border: 1px solid #c9c9c9;
  border-radius: 999px; background: #fff; color: #1a1a1a; font-size: .98rem; white-space: nowrap; }
.tag b { font-weight: 600; }
.tag i { font-style: normal; font-size: .88em; color: #5f5f5f; }
.tag.unsure { border-style: dashed; border-color: #9a9a9a; color: #5f5f5f; }
.mark { font-size: .85em; }
.positive .mark { color: #1b64be; }
.neutral .mark { color: #767676; }
.negative .mark { color: #c62f30; }
.flag { color: #7b1113; font-size: .92rem; font-weight: 600; }
.quiet { color: #5f5f5f; font-size: .95rem; }
.why { margin: .4rem 0 0; color: #5f5f5f; font-size: .9rem; }
.card { width: 100%; border-collapse: collapse; border-top: 3px solid #7b1113; font-size: 1rem; color: #1a1a1a; }
.card th, .card td { padding: .5rem .55rem; border-bottom: 1px solid #e2e2e2; text-align: left;
  vertical-align: middle; }
.card thead th { font-size: .95rem; font-weight: 600; white-space: nowrap; }
.card tbody th { width: 31%; font-weight: 600; }
.card tbody tr.empty th { color: #8a8a8a; font-weight: 400; }
.card td { width: 23%; }
.card .number { width: 1.5rem; height: 1.5rem; margin: .1rem .2rem .1rem 0; font-size: .8rem; }
.card td.positive .number, .card td.positive .bar { background: #1b64be; }
.card td.neutral .number, .card td.neutral .bar { background: #767676; }
.card td.negative .number, .card td.negative .bar { background: #c62f30; }
.tally { display: flex; align-items: center; gap: .5rem; }
.tally .count { min-width: 2.2ch; text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }
.tally .room { flex: 1; }
.tally .bar { height: .7rem; min-width: 3px; border-radius: 0 4px 4px 0; }
.meters { width: 100%; border-collapse: collapse; color: #1a1a1a; }
.meters td { padding: .6rem .5rem .6rem 0; border-bottom: 1px solid #e2e2e2; vertical-align: middle; }
.meters .name { width: 50%; line-height: 1.3; }
.meters .name small { display: block; color: #5f5f5f; font-size: .88rem; }
.meters .track { height: .7rem; border-radius: 4px; background: #f1e3e3; }
.meters .fill { height: 100%; border-radius: 4px; background: #a3262a; }
.meters .figure { width: 3.6rem; padding-right: 0; text-align: right; font-weight: 600;
  font-variant-numeric: tabular-nums; }
.checked { margin: .9rem 0 .3rem; color: #5f5f5f; font-size: .95rem; }
</style>
"""


@st.cache_resource(show_spinner="Loading the model. The first start also trains it, which takes a few seconds.")
def load_model():
    """Load the selected model and a short name for it. The name changes when the data or the training does."""
    bundle, training_run = load_selected_model()
    return bundle, hashlib.sha256(json.dumps(training_run, sort_keys=True).encode()).hexdigest()[:16]


@st.cache_data(max_entries=4, show_spinner="Reading the reviews.")
def label_reviews(reviews, positions, model_name):
    """Run the model on one column of reviews. Return a table with one row per label, and three counts.

    Streamlit keeps the result for the same reviews, row numbers, and model, so choosing a filter or working in
    another tab does not run the model again. The model's name is passed only so that a new model gets new results.
    The counts are the rows read before the sentence limit, the rows among them that hold a sentence, and the
    sentences.
    """
    results = analyze_reviews(load_model()[0], reviews, max_sentences=MAX_SENTENCES)
    rows = [
        {
            "Review": number, "Sentence": result["sentence"], "Aspect": label["aspect"],
            "Sentiment": label["sentiment"], "Unsure": is_unsure(label),
            # Not rounded, so the downloaded values agree with the Unsure column at its cutoffs.
            "Aspect confidence": label["aspect_confidence"],
            "Sentiment confidence": label["sentiment_confidence"],
        }
        for number, review in zip(positions, results) for result in review for label in result["labels"]
    ]
    labels = pd.DataFrame(rows, columns=LABEL_COLUMNS)
    return labels, len(results), sum(bool(review) for review in results), sum(len(review) for review in results)


@st.cache_data(show_spinner="Scoring the model on the test sentences.")
def load_test_results():
    """Score the selected model on the test split and keep its detailed predictions."""
    splits, audit = load_splits()
    report, _, _, models = evaluate(splits, audit)
    records = splits["test"]
    predictions = analyze_sentences(models[report["selected_variant"]], [record["text"] for record in records])
    return report, records, predictions


def tag(label, note=""):
    """Render one aspect–sentiment pair. A dashed outline marks a pair the model is unsure about."""
    unsure = "aspect_confidence" in label and is_unsure(label)
    note = note or ("unsure" if unsure else "")
    return (
        f'<span class="tag {label["sentiment"]}{" unsure" if unsure else ""}">'
        f'<b>{label["aspect"]}</b><span class="mark">{MARKS[label["sentiment"]]}</span>{label["sentiment"]}'
        + (f"<i>{escape(note)}</i>" if note else "")
        + "</span>"
    )


def sentence_list(results, bundle=None):
    """Render the sentences of one review with their labels. Pass the model to add the words behind each label."""
    items = []
    for number, result in enumerate(results, start=1):
        tags = "".join(tag(label) for label in result["labels"]) or NO_ASPECT
        if is_mixed(result["labels"]):
            tags += '<span class="flag">praise and a complaint</span>'
        why = ""
        if bundle is not None:
            for label in result["labels"]:
                terms = explain(bundle, result["sentence"], label["aspect"], label["sentiment"], count=3)["sentiment"]
                words = ", ".join(escape(term) for term, _ in terms) or "no single word stands out"
                why += f'<p class="why">{label["aspect"]} {label["sentiment"]} because of: {words}</p>'
        items.append(
            f'<div class="sentence"><span class="number">{number}</span><div>'
            f'<p class="said">{escape(result["sentence"])}</p><div class="tags">{tags}</div>{why}</div></div>'
        )
    return f'<div>{"".join(items)}</div>'


def comment_card(cell, filled):
    """Render the aspect-by-sentiment grid. `cell` returns the HTML for one aspect and sentiment."""
    head = "".join(
        f'<th class="{sentiment}"><span class="mark">{MARKS[sentiment]}</span> {sentiment.capitalize()}</th>'
        for sentiment in SENTIMENTS
    )
    rows = ""
    for aspect in MAMS_ASPECTS:
        cells = "".join(f'<td class="{sentiment}">{cell(aspect, sentiment)}</td>' for sentiment in SENTIMENTS)
        rows += f'<tr class="{"" if aspect in filled else "empty"}"><th>{aspect}</th>{cells}</tr>'
    return f'<table class="card"><thead><tr><th>Aspect</th>{head}</tr></thead><tbody>{rows}</tbody></table>'


def counted(number, noun):
    """Write a count with its noun, such as "1 sentence" or "12 labels"."""
    return f"{number:,} {noun}" + ("" if number == 1 else "s")


def join_numbers(numbers):
    """Write a list of sentence numbers as text, such as "Sentences 1, 3 and 4"."""
    if len(numbers) == 1:
        return f"Sentence {numbers[0]}"
    return "Sentences " + ", ".join(str(number) for number in numbers[:-1]) + f" and {numbers[-1]}"


def show_one_review(bundle):
    left, right = st.columns([3, 2], gap="large")
    with left:
        example = st.selectbox("Start from an example, then edit it or write your own", list(EXAMPLES))
        with st.form("review", border=False):
            text = st.text_area("Review", value=EXAMPLES[example], height=170, key=f"review-{example}")
            show_words = st.toggle("Show the words behind each label")
            st.form_submit_button("Read review", type="primary")
        analyzed = analyze_reviews(bundle, [text], max_sentences=MAX_SENTENCES_IN_ONE_REVIEW)
        if not analyzed:
            st.error(f"This text has more than {MAX_SENTENCES_IN_ONE_REVIEW} sentences. Paste one review at a time.")
            return
        results = analyzed[0]
        if not results:
            st.info("Write a review in the box, then choose Read review.")
            return
        st.html(sentence_list(results, bundle if show_words else None))

    numbers = {}
    for number, result in enumerate(results, start=1):
        for label in result["labels"]:
            numbers.setdefault((label["aspect"], label["sentiment"]), []).append(number)
    labels = [label for result in results for label in result["labels"]]
    mixed = [number for number, result in enumerate(results, start=1) if is_mixed(result["labels"])]

    def cell(aspect, sentiment):
        return "".join(f'<span class="number">{number}</span>' for number in numbers.get((aspect, sentiment), []))

    with right:
        st.subheader("Comment card")
        st.caption("The model fills in the card a guest might have ticked. Each number points to a sentence.")
        st.html(comment_card(cell, {aspect for aspect, _ in numbers}))
        unsure = sum(is_unsure(label) for label in labels)
        summary = f"{counted(len(results), 'sentence')} and {counted(len(labels), 'label')}."
        if unsure:
            summary += f" The model is unsure about {unsure} of them, shown with a dashed outline."
        st.write(summary)
        if mixed:
            verb = "mixes" if len(mixed) == 1 else "mix"
            st.write(f"{join_numbers(mixed)} {verb} praise and a complaint.")
        elif is_mixed(labels):
            st.write("The review as a whole holds both praise and complaints.")


# A value can be as long as the largest file the demo accepts. Python's own limit is 131,072 characters.
csv.field_size_limit(MAX_UPLOAD_MB * 1024 * 1024)


def unique_names(names):
    """Give every column its own name. A blank name becomes "Column N" and a repeated name gets a number in brackets.

    A name that is in the file is never given to another column. Without that rule the header
    "Review, Review, Review (2)" would end up with two columns called "Review (2)".
    """
    in_file = {name for name in names if name}
    taken, unique, next_copy = set(), [], {}
    for number, name in enumerate(names, start=1):
        if not name or name in taken:
            base = name or f"Column {number}"
            candidate = None if name else base  # A blank name first tries "Column N" itself.
            copy = next_copy.get(base, 2)
            while candidate is None or candidate in in_file or candidate in taken:
                candidate = f"{base} ({copy})"
                copy += 1
            next_copy[base] = copy  # The next repeat of this name starts where this one stopped.
            name = candidate
        taken.add(name)
        unique.append(name)
    return unique


class DecodedLines:
    """Iterate over the lines of encoded text, with their line ends, decoding each line only when it is asked for.

    Nothing past the line being read is looked at. A byte that cannot be decoded therefore matters only once its
    own line is read, and never for rows before it. The text has to be in an encoding that writes line ends as
    single bytes, which holds for UTF-8 and Windows-1252.
    """

    def __init__(self, data, encoding):
        self.data, self.encoding = data, encoding
        self.position = len(UTF8_MARK) if data.startswith(UTF8_MARK) else 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.position >= len(self.data):
            raise StopIteration
        match = LINE_END.search(self.data, self.position)
        end = match.end() if match else len(self.data)
        line = self.data[self.position:end].decode(self.encoding)
        self.position = end
        return line


def read_table(source):
    """Read the first MAX_REVIEWS rows of a CSV file of reviews as a table of text.

    Return the table and whether the file has more rows. The table is None after an error has been shown.
    The header is the first row that has text or a comma, so a header without names gets "Column N" names.
    The table's index is each row's position in the file below the header, counting empty rows, so that a review
    number points at the same row as in a spreadsheet. Reading stops at the limit, and nothing past it is decoded
    or parsed, so a large file costs no more than a small one and its later rows cannot affect the rows that are
    read. Files that are not UTF-8 are read as Windows-1252, the encoding Excel uses for plain CSV files.
    """
    data = source.read_bytes() if isinstance(source, Path) else source.getvalue()
    if data.startswith(UTF16_MARKS):
        st.error("This file is saved as UTF-16 or UTF-32 text. Save it as CSV with UTF-8 encoding and upload it again.")
        return None, False
    for encoding in ("utf-8", "cp1252"):
        # Strict parsing reports a quote that is never closed. The default merges the rest of the file into one review.
        lines = DecodedLines(data, encoding)
        reader = csv.reader(lines, strict=True)
        rows, more, position = [], False, 0
        try:
            for row in reader:
                if any("\x00" in field for field in row):
                    raise UnicodeError("NUL characters mean the file was decoded with the wrong encoding.")
                blank = not any(field.strip() for field in row)
                if not rows:  # Still looking for the header.
                    if blank and len(row) < 2:
                        continue  # An empty line above the header. A row of commas is a header without names.
                    if len(row) > MAX_COLUMNS:
                        st.error(f"This file has {len(row):,} columns. The demo reads files with up to {MAX_COLUMNS}.")
                        return None, False
                    rows.append((reader.line_num, position, row))
                    continue
                position += 1  # Every row below the header counts toward the limit, empty or not.
                if not blank:
                    rows.append((reader.line_num, position, row))
                if position == MAX_REVIEWS:
                    # Stop here without reading further, so a broken row past the limit cannot fail the file.
                    more = ROW_CONTENT.search(data, lines.position) is not None
                    break
            break
        except UnicodeError:
            continue
        except csv.Error as error:
            st.error(f"This file could not be read as a CSV table. Save it as CSV again and upload it. ({error})")
            return None, False
    else:
        st.error("This file could not be read as text. Save it as CSV with UTF-8 encoding and upload it again.")
        return None, False
    if len(rows) < 2 and position == MAX_REVIEWS:
        st.error(f"The first {MAX_REVIEWS:,} rows below the header are empty. Remove them and upload the file again.")
        return None, False
    if len(rows) < 2:
        st.error("This file needs a header row and at least one review below it. Add them and upload it again.")
        return None, False
    header = unique_names([name.strip() for name in rows[0][2]])
    for line, _, row in rows[1:]:
        if any(field.strip() for field in row[len(header):]):
            st.error(
                f"Line {line} has more values than the header row. If a review contains commas, "
                "put the review in double quotes, then upload the file again."
            )
            return None, False
    table = pd.DataFrame(
        [(row + [""] * len(header))[:len(header)] for _, _, row in rows[1:]], columns=header,
        index=[position for _, position, _ in rows[1:]],
    )
    return table, more


def spreadsheet_safe(text):
    """Keep a spreadsheet from running downloaded text as a formula.

    Excel and similar programs treat a cell that starts with =, +, -, @, a tab, or a carriage return as a formula.
    A leading apostrophe makes them show the cell as plain text.
    """
    return "'" + text if text.lstrip(" ").startswith(("=", "+", "-", "@", "\t", "\r")) else text


def labels_csv(labels):
    """Write a table of labels as a CSV file for a spreadsheet.

    Sentences are made safe against formulas. The byte order mark at the start tells Excel that the file is UTF-8.
    Without it, accents and curly quotes come out wrong there.
    """
    safe = labels.assign(Sentence=labels["Sentence"].map(spreadsheet_safe))
    return safe.to_csv(index=False).encode("utf-8-sig")


def show_many_reviews(model_name):
    file_side, column_side = st.columns([3, 2], gap="large")
    with file_side:
        upload = st.file_uploader("CSV file with a header row and one review per row", type="csv",
                                  max_upload_size=MAX_UPLOAD_MB)
        # Reading is not kept between runs. It stops at the row limit, which takes less time than comparing files.
        table, more = read_table(upload if upload is not None else SAMPLE_FILE)
    if table is None:
        return
    columns = list(table.columns)
    longest = max(columns, key=lambda column: table[column].str.len().mean())
    with column_side:
        column = st.selectbox("Column with the review text", columns, index=columns.index(longest))
        if upload is None:
            st.caption(f"Showing {counted(len(table), 'sample review')} written for this demo. Upload a file to replace them.")
    if more:
        st.warning(f"This file has more than {MAX_REVIEWS:,} rows. The demo reads the first {MAX_REVIEWS:,}.")

    pairs, read, reviews, sentences = label_reviews(tuple(table[column]), tuple(table.index.tolist()), model_name)
    if read < len(table):
        if not read:
            st.error(f"The first review has more than {MAX_SENTENCES:,} sentences, which is more than the demo reads.")
            return
        st.warning(f"The demo stops at {MAX_SENTENCES:,} sentences. It read the file up to row {table.index[read - 1]:,}.")
    if pairs.empty:
        st.info("The model found no aspects in this column. Choose the column that holds the review text.")
        return
    summary = f"{counted(reviews, 'review')}, {counted(sentences, 'sentence')}, and {counted(len(pairs), 'label')}."
    if reviews < read:  # A row without a sentence in this column is not a review.
        empty = read - reviews
        summary += f" {counted(empty, 'row')} {'has' if empty == 1 else 'have'} no text in this column."
    st.write(summary)
    if st.toggle("Leave out labels the model is unsure about"):
        pairs = pairs[~pairs["Unsure"]]

    left, right = st.columns([5, 6], gap="large")
    counts = Counter(zip(pairs["Aspect"], pairs["Sentiment"]))
    largest = max(counts.values(), default=1)

    def cell(aspect, sentiment):
        count = counts[aspect, sentiment]
        if not count:
            return ""
        return (f'<div class="tally"><span class="count">{count}</span><div class="room">'
                f'<div class="bar" style="width:{100 * count / largest:.0f}%"></div></div></div>')

    with left:
        st.subheader("Comment card, tallied")
        st.caption("How many labels of each kind the model found across all reviews.")
        st.html(comment_card(cell, set(pairs["Aspect"])))
    with right:
        st.subheader("Read the sentences")
        aspects = st.pills("Aspect", MAMS_ASPECTS, selection_mode="multi")
        sentiments = st.pills("Sentiment", SENTIMENTS, selection_mode="multi")
        shown = pairs[
            pairs["Aspect"].isin(aspects or MAMS_ASPECTS) & pairs["Sentiment"].isin(sentiments or SENTIMENTS)
        ]
        st.dataframe(shown, hide_index=True, height=330, column_order=TABLE_COLUMNS, column_config={
            "Review": st.column_config.NumberColumn(width="small"),
            "Sentence": st.column_config.TextColumn(width="large"),
            "Unsure": st.column_config.CheckboxColumn(width="small"),
        })
        st.download_button("Download these rows as CSV", labels_csv(shown),
                           file_name="review_labels.csv", mime="text/csv")


def show_reliability():
    report, records, predictions = load_test_results()
    scores = report["systems"][report["selected_variant"]]["scores"]
    results = [compare_pairs(record, predicted) for record, predicted in zip(records, predictions, strict=True)]
    st.write(
        f"People labeled {len(records)} restaurant sentences that the model never saw while it was trained. "
        "The scores show how often the model agrees with those labels. "
        "Every one of these sentences holds at least two aspects with different sentiments, so they are harder than most."
    )
    left, right = st.columns([2, 3], gap="large")
    with left:
        rows = "".join(
            f'<tr><td class="name">{name}<small>{unit}</small></td>'
            f'<td><div class="track"><div class="fill" style="width:{100 * scores[score]:.0f}%"></div></div></td>'
            f'<td class="figure">{scores[score]:.2f}</td></tr>'
            for score, (name, unit) in SCORES.items()
        )
        st.html(f'<table class="meters">{rows}</table>')
        right_by_confidence = {True: [], False: []}
        for record, predicted in zip(records, predictions, strict=True):
            expected = {label["aspect"]: label["sentiment"] for label in record["labels"]}
            for label in predicted:
                right_by_confidence[is_unsure(label)].append(expected.get(label["aspect"]) == label["sentiment"])
        sure, unsure = right_by_confidence[False], right_by_confidence[True]
        if sure and unsure:
            st.write(
                f"Labels the model is sure about are right {sum(sure) / len(sure):.0%} of the time. "
                f"Labels it marks as unsure are right {sum(unsure) / len(unsure):.0%} of the time."
            )
        st.caption("TF-IDF and logistic regression trained on MAMS-ACSA restaurant sentences (Jiang et al., 2019).")
    with right:
        st.subheader("Check it against the test sentences")
        kind = st.segmented_control("Test sentences to draw from", list(TEST_FILTERS), default="Any sentence")
        st.session_state.setdefault("draw", 0)
        if st.button("Show another sentence"):
            st.session_state.draw += 1
        choices = [index for index, result in enumerate(results) if TEST_FILTERS[kind or "Any sentence"](result)]
        if not choices:
            st.info("No test sentence fits this choice.")
            return
        index = Random(f"{kind}-{st.session_state.draw}").choice(choices)
        record, predicted, result = records[index], predictions[index], results[index]
        expected = {label["aspect"]: label["sentiment"] for label in record["labels"]}
        people = "".join(
            tag(label, "missed by the model" if label["aspect"] in result["missed"] else "") for label in record["labels"]
        )
        model = ""
        for label in predicted:
            if label["aspect"] in result["correct"]:
                note = "✓ right"
            elif label["aspect"] in result["extra"]:
                note = "✗ not labeled by people"
            else:
                note = f"✗ people said {expected[label['aspect']]}"
            model += tag(label, note)
        st.html(
            f'<p class="said">{escape(record["text"])}</p>'
            f'<p class="checked">People labeled it</p><div class="tags">{people}</div>'
            f'<p class="checked">The model says</p><div class="tags">{model or NO_ASPECT}</div>'
        )
        st.caption("A dashed outline marks a label the model is unsure about.")


def main():
    st.set_page_config(page_title="Restaurant feedback by aspect", layout="wide")
    if not st.get_option("client.disableDataExport"):
        # The table's own CSV download and copy skip spreadsheet_safe, so the download button is the only way to
        # export. The page learns about this setting when a run starts, so the first run starts over.
        st.set_option("client.disableDataExport", True)
        st.rerun()
    os.chdir(APP_DIR)  # The training code uses paths relative to the project folder.
    st.html(STYLE)
    bundle, model_name = load_model()
    st.title("Restaurant feedback by aspect")
    st.write(
        "A star rating hides what a guest liked and what went wrong. This demo reads a review one sentence at a time "
        "and marks the aspects it mentions and how the guest felt about each."
    )
    one_review, many_reviews, reliability = st.tabs(["One review", "Many reviews", "How reliable is it?"])
    with one_review:
        show_one_review(bundle)
    with many_reviews:
        show_many_reviews(model_name)
    with reliability:
        show_reliability()


if __name__ == "__main__":
    main()
