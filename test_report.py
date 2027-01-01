"""Regression tests for offline checks, with no inference or network access."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import report


class ReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        results = self.root / "results"
        results.mkdir()
        for name in report.ARCHIVE:
            shutil.copyfile(report.ROOT / "results" / name, results / name)
        for name in ("candidate.patch", "README.md"):
            shutil.copyfile(report.ROOT / name, self.root / name)
        self.path = results / "prompt-1024.json"
        self.data = json.loads(self.path.read_bytes())["measurements"]

    def test_archive_and_windows_line_endings(self):
        expected = report.archived_table(self.root, check=True)
        for path in self.root.rglob("*"):
            if path.is_file():
                text = path.read_text(encoding="utf-8")
                path.write_bytes(text.replace("\n", "\r\n").encode())
        self.assertEqual(report.archived_table(self.root, check=True), expected)

    def test_missing_run(self):
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "prompt-1024"):
            report.archived_table(self.root)

    def test_changed_sample_even_if_table_unchanged(self):
        raw = self.path.read_bytes()
        sample = str(self.data[0]["ns"]["suffix"][0]).encode()
        self.path.write_bytes(raw.replace(sample, str(int(sample) + 1).encode(), 1))
        self.assertEqual(
            report.archived_table(self.root), report.archived_table(report.ROOT)
        )
        with self.assertRaisesRegex(ValueError, "archive"):
            report.archived_table(self.root, check=True)

    def test_changed_patch(self):
        (self.root / "candidate.patch").write_bytes(b"other patch")
        with self.assertRaisesRegex(ValueError, "candidate.patch"):
            report.archived_table(self.root, check=True)

    def test_changed_table(self):
        readme = self.root / "README.md"
        text = readme.read_text(encoding="utf-8")
        readme.write_text(text.replace("| suffix |", "| dense |", 1), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "README"):
            report.archived_table(self.root, check=True)

    def test_missing_control_everywhere(self):
        for leg in self.data:
            del leg["outputs"]["generate"]
        with self.assertRaisesRegex(ValueError, "outputs"):
            report.validate(self.data)

    def test_invalid_and_mismatched_digests(self):
        for digest, message in [("xyz", "invalid"), ("0" * 64, "differs")]:
            self.data[1]["outputs"]["mixed"] = digest
            with self.assertRaisesRegex(ValueError, message):
                report.validate(self.data)

    def test_bad_timings(self):
        for times in ([], [True] * 7, [1.0] * 7, [0] * 7, [-1] * 7):
            self.data[3]["ns"]["dense"] = times
            with self.assertRaisesRegex(ValueError, "A2 dense"):
                report.validate(self.data)

    def test_reordered_legs(self):
        with self.assertRaisesRegex(ValueError, "order"):
            report.validate(self.data[::-1])

    def test_plain_and_timestamped_logs(self):
        path = self.root / "step.log"
        lines = ["MEASURED " + json.dumps(item) for item in self.data]
        expected = "\n".join(
            row.replace("prompt-1024", "rerun")
            for row in report.archived_table(self.root).splitlines()
            if "prompt-1536" not in row
        )
        for prefix in ("", "2026-12-26T19:28:48.4328464Z "):
            path.write_text("setup\n" + "\n".join(prefix + line for line in lines))
            self.assertEqual(report.log_table(path), expected)
        for records in (lines[:-1], lines * 2):
            path.write_text("\n".join(records))
            with self.assertRaises(ValueError):
                report.log_table(path)

    def test_duplicate_json_keys(self):
        path = self.root / "bad.log"
        path.write_text('MEASURED {"leg": "B2", "leg": "A1"}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            report.log_table(path)


if __name__ == "__main__":
    unittest.main()
