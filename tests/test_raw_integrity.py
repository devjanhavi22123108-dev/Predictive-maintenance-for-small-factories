"""Tests for the checksum helpers and the actual raw files."""
import tempfile
import unittest
from pathlib import Path

from src import check_environment as env
from src import paths


class TestChecksumHelpers(unittest.TestCase):

    def test_sha256_known_value(self):
        # Standard SHA-256 test vector: SHA-256("abc")
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"abc")
        try:
            self.assertEqual(
                env.sha256_of(Path(f.name)),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )
        finally:
            Path(f.name).unlink()

    def test_sha256_changes_when_content_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.bin"
            p.write_bytes(b"hello")
            before = env.sha256_of(p)
            p.write_bytes(b"hellO")
            self.assertNotEqual(before, env.sha256_of(p))

    def test_manifest_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = Path(tmp) / "M.sha256"
            m.write_text("aa11  sub/one.bin\nbb22  two.bin\n\n")
            self.assertEqual(env.read_manifest(m),
                             {"sub/one.bin": "aa11", "two.bin": "bb22"})

    def test_write_bit_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "f.txt"
            p.write_text("x")
            p.chmod(0o644)
            self.assertTrue(env.has_write_bits(p))
            p.chmod(0o444)
            self.assertFalse(env.has_write_bits(p))


class TestActualRawFiles(unittest.TestCase):
    """Skipped (not failed) if the raw files have not been placed yet."""

    def setUp(self):
        if not paths.CHECKSUM_MANIFEST.exists():
            self.skipTest("CHECKSUMS.sha256 missing")
        self.entries = env.read_manifest(paths.CHECKSUM_MANIFEST)
        missing = [r for r in self.entries if not (paths.RAW_DIR / r).exists()]
        if missing:
            self.skipTest(f"raw files not placed yet: {missing}")

    def test_manifest_lists_the_three_expected_files(self):
        self.assertEqual(
            set(self.entries),
            {"nasa_original/mill.mat", "nasa_original/Readme.pdf",
             "provided_cleaned/clean_milling_data.csv"},
        )

    def test_checksums_match(self):
        for rel, expected in self.entries.items():
            with self.subTest(file=rel):
                self.assertEqual(env.sha256_of(paths.RAW_DIR / rel), expected)

    def test_raw_files_have_no_write_permission(self):
        for rel in self.entries:
            with self.subTest(file=rel):
                self.assertFalse(env.has_write_bits(paths.RAW_DIR / rel))


if __name__ == "__main__":
    unittest.main()
