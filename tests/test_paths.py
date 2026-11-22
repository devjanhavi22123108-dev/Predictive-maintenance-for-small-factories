"""Tests for the raw-data write guard in src/paths.py."""
import os
import tempfile
import unittest
from pathlib import Path

from src import paths


class TestRawWriteGuard(unittest.TestCase):

    def test_path_inside_raw_is_rejected(self):
        with self.assertRaises(PermissionError):
            paths.safe_output_path(paths.RAW_DIR / "new_file.csv")

    def test_raw_dir_itself_is_rejected(self):
        with self.assertRaises(PermissionError):
            paths.safe_output_path(paths.RAW_DIR)

    def test_existing_raw_file_is_rejected(self):
        with self.assertRaises(PermissionError):
            paths.safe_output_path(paths.NASA_MAT)

    def test_dotdot_trick_is_rejected(self):
        sneaky = paths.PROCESSED_DIR / ".." / "raw" / "nasa_original" / "x.csv"
        with self.assertRaises(PermissionError):
            paths.safe_output_path(sneaky)

    def test_symlink_into_raw_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            link = Path(tmp) / "link_to_raw"
            try:
                os.symlink(paths.RAW_DIR, link)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks not available on this system")
            with self.assertRaises(PermissionError):
                paths.safe_output_path(link / "x.csv")

    def test_processed_path_is_allowed(self):
        p = paths.PROCESSED_DIR / "features.csv"
        self.assertEqual(paths.safe_output_path(p), p)

    def test_models_and_reports_are_allowed(self):
        paths.safe_output_path(paths.MODELS_DIR / "model.joblib")
        paths.safe_output_path(paths.REPORTS_DIR / "report.md")

    def test_similar_folder_name_is_not_confused_with_raw(self):
        # "raw_backup" starts with "raw" but is NOT inside data/raw
        p = paths.DATA_DIR / "raw_backup" / "x.csv"
        self.assertFalse(paths.is_inside_raw(p))


if __name__ == "__main__":
    unittest.main()
