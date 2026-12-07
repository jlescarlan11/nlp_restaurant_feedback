import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "parse_semeval.py"
FIXTURE = ROOT / "tests" / "fixtures" / "restaurants.xml"


class ParseSemEvalTests(unittest.TestCase):
    def run_parser(self, path, *arguments):
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(path), *arguments],
            capture_output=True,
            encoding="utf-8",
            check=False,
        )

    def test_preserves_sentence_text_and_all_category_polarities(self):
        result = self.run_parser(FIXTURE)

        self.assertEqual(result.returncode, 0, result.stderr)
        records = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([record["sentence_id"] for record in records], [
            "sample-1", "sample-2", "sample-3",
        ])
        self.assertEqual(records[0]["text"],
                         "The café’s noodles were great, but service was slow & inattentive.")
        self.assertEqual(records[0]["labels"], [
            {"aspect": "food", "sentiment": "positive"},
            {"aspect": "service", "sentiment": "negative"},
        ])
        self.assertEqual(records[1]["labels"], [
            {"aspect": "anecdotes/miscellaneous", "sentiment": "conflict"},
        ])
        self.assertEqual(records[2]["labels"], [])

    def test_reports_unknown_labels_without_emitting_partial_records(self):
        invalid_xml = FIXTURE.read_text(encoding="utf-8").replace(
            'polarity="conflict"', 'polarity="unknown"'
        )
        with tempfile.TemporaryDirectory() as directory:
            invalid_file = Path(directory) / "invalid.xml"
            invalid_file.write_text(invalid_xml, encoding="utf-8")
            result = self.run_parser(invalid_file)

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("sample-2", result.stderr)
        self.assertIn("unknown", result.stderr)

    def test_rejects_a_release_with_no_category_annotations(self):
        unlabeled_xml = '<sentences><sentence id="phase-a"><text>Nice room.</text></sentence></sentences>'
        with tempfile.TemporaryDirectory() as directory:
            unlabeled_file = Path(directory) / "unlabeled.xml"
            unlabeled_file.write_text(unlabeled_xml, encoding="utf-8")
            result = self.run_parser(unlabeled_file)

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("no aspect category annotations", result.stderr)

    def test_mams_uses_split_qualified_ids_and_mams_categories(self):
        mams_xml = """<sentences><sentence>
        <text>The café had friendly staff &amp; a noisy location.</text>
        <aspectCategories>
          <aspectCategory category="staff" polarity="positive"/>
          <aspectCategory category="place" polarity="negative"/>
        </aspectCategories>
        </sentence></sentences>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "val.xml"
            path.write_text(mams_xml, encoding="utf-8")
            result = self.run_parser(path, "--mams-split", "val")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {
            "sentence_id": "mams-acsa:val:1",
            "text": "The café had friendly staff & a noisy location.",
            "labels": [
                {"aspect": "staff", "sentiment": "positive"},
                {"aspect": "place", "sentiment": "negative"},
            ],
        })
