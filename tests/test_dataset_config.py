"""Private names must never appear in metadata used for public outputs."""

import json
from pathlib import Path
import tempfile
import unittest

from utils.dataset_config import load_dataset_config


class DatasetConfigTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "dataset").mkdir()
        self.path = self.root / "dataset/dataset.local.json"
        self.record = dict(subject_id="subject_001", slide_filename="private_slide.svs",
                           source_id="private_legacy_id", category="ND", cohort="A", sex="F")

    def write_config(self, records, **kwargs):
        self.path.write_text(json.dumps(dict(subjects=records, **kwargs)))

    def test_private_fields_are_excluded_and_order_is_preserved(self):
        other = self.record | dict(subject_id="subject_002", slide_filename="other_slide.svs")
        self.write_config([other, self.record], preview_subject="subject_001")
        metadata, slides, preview = load_dataset_config(self.root)
        self.assertEqual(list(metadata), ["subject_002", "subject_001"])
        self.assertEqual(preview, "subject_001")
        self.assertEqual(slides[preview], self.root / "dataset/raw_wsis/private_slide.svs")
        self.assertEqual(metadata[preview], dict(category="ND", cohort="A", sex="F"))
        self.assertNotIn("private_", json.dumps(metadata))

    def test_invalid_or_ambiguous_configuration_is_rejected(self):
        for records in ([], [self.record, self.record],
                        [self.record | dict(subject_id="private_legacy_id")],
                        [self.record | dict(slide_filename="../private_slide.svs")],
                        [self.record | dict(category="unknown")],
                        [self.record, self.record | dict(subject_id="subject_002")]):
            with self.subTest(records=records):
                self.write_config(records)
                with self.assertRaises(ValueError):
                    load_dataset_config(self.root)
        self.write_config([self.record], preview_subject="subject_999")
        with self.assertRaises(ValueError):
            load_dataset_config(self.root)

    def test_missing_local_configuration_has_actionable_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "dataset.example.json"):
            load_dataset_config(self.root)


if __name__ == "__main__":
    unittest.main()
