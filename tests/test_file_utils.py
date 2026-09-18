"""Tests for upload filename sanitization — the regression suite for path traversal."""

from __future__ import annotations

from pathlib import Path

import pytest

from file_utils import (
    is_within_directory,
    safe_join,
    sanitize_filename,
    temporary_upload_dir,
)


class TestPathTraversal:
    @pytest.mark.parametrize(
        "malicious",
        [
            "../../evil.pdf",
            "../../../etc/passwd",
            "..\\..\\evil.pdf",
            "..\\..\\windows\\system32\\evil.pdf",
            "/etc/passwd",
            "/absolute/path/evil.pdf",
            "C:\\Windows\\System32\\evil.pdf",
            "....//....//evil.pdf",
            "subdir/../../evil.pdf",
        ],
    )
    def test_sanitized_name_has_no_path_components(self, malicious):
        result = sanitize_filename(malicious)
        assert "/" not in result
        assert "\\" not in result
        assert not result.startswith("..")
        assert not Path(result).is_absolute()

    @pytest.mark.parametrize(
        "malicious",
        ["../../evil.pdf", "..\\..\\evil.pdf", "/etc/passwd", "C:\\Windows\\evil.pdf"],
    )
    def test_safe_join_cannot_escape_the_target_directory(self, malicious, tmp_path):
        joined = safe_join(tmp_path, malicious)
        assert is_within_directory(joined, tmp_path)
        assert joined.parent == tmp_path

    def test_writing_through_safe_join_stays_contained(self, tmp_path):
        """End-to-end: the bytes must land inside tmp_path, nowhere else."""
        target = safe_join(tmp_path, "../../../../../../tmp/pwned.pdf")
        target.write_bytes(b"%PDF-1.4 test")
        assert target.exists()
        assert is_within_directory(target, tmp_path)
        assert [p.name for p in tmp_path.iterdir()] == ["pwned.pdf"]

    def test_null_byte_is_stripped(self):
        assert "\x00" not in sanitize_filename("evil\x00.pdf")


class TestSanitization:
    def test_ordinary_names_survive_intact(self):
        assert sanitize_filename("sepsis_guideline.pdf") == "sepsis_guideline.pdf"
        assert sanitize_filename("MI-management-2024.pdf") == "MI-management-2024.pdf"

    def test_empty_and_dot_names_get_a_fallback(self):
        assert sanitize_filename("") == "upload.pdf"
        assert sanitize_filename(None) == "upload.pdf"
        assert sanitize_filename("...") == "upload.pdf"
        assert sanitize_filename("   ") == "upload.pdf"

    def test_missing_extension_gets_the_default(self):
        assert sanitize_filename("guideline") == "guideline.pdf"

    def test_windows_reserved_names_are_defused(self):
        assert sanitize_filename("CON.pdf") != "CON.pdf"
        assert sanitize_filename("LPT1.pdf").startswith("upload_")

    def test_overlong_names_are_capped(self):
        result = sanitize_filename("a" * 500 + ".pdf")
        assert len(result) <= 110

    def test_shell_metacharacters_are_neutralized(self):
        result = sanitize_filename("file;rm -rf ~.pdf")
        assert ";" not in result and " " not in result

    def test_unicode_is_normalized_without_crashing(self):
        assert sanitize_filename("café_guideline.pdf").endswith(".pdf")


class TestTemporaryDirectory:
    def test_directory_exists_inside_and_is_removed_after(self):
        with temporary_upload_dir() as tmp:
            assert tmp.exists() and tmp.is_dir()
            captured = tmp
        assert not captured.exists()

    def test_concurrent_directories_do_not_collide(self):
        with temporary_upload_dir() as a, temporary_upload_dir() as b:
            assert a != b
