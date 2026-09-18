"""
file_utils.py
=============
Safe handling of user-supplied filenames.

The Streamlit app accepts uploaded PDFs, and an uploaded file's ``name`` is entirely
attacker-controlled. The pre-audit code did:

    target_path = Path("/tmp") / uf.name          # app.py, before the audit

which has two defects. It hardcodes a POSIX path that does not exist on Windows, and it
joins an untrusted name onto a directory: ``Path("/tmp") / "../../etc/authorized_keys"``
resolves outside ``/tmp``. ``pathlib`` offers no protection here — joining an absolute
path discards the left operand entirely, so ``Path("/tmp") / "/etc/passwd"`` is
``/etc/passwd``.

This module is kept free of Streamlit imports so the sanitization logic can be unit
tested without a browser session; see ``tests/test_file_utils.py``.
"""

from __future__ import annotations

import ntpath
import posixpath
import re
import tempfile
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from logging_utils import get_logger

logger = get_logger(__name__)

#: Characters permitted in a sanitized filename stem.
_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]")

#: Fallback stem when a name sanitizes down to nothing.
_FALLBACK_STEM = "upload"

#: Cap on the stored filename length, below common filesystem limits.
_MAX_STEM_LENGTH = 100


def sanitize_filename(raw_name: str | None, default_suffix: str = ".pdf") -> str:
    """Reduce an arbitrary user-supplied name to a safe, bare filename.

    Handles, in order: Unicode normalization; both POSIX and Windows path separators (a
    Windows-style ``..\\..\\evil.pdf`` is not stripped by ``posixpath`` alone); leading
    dots; character filtering; length capping; and reserved Windows device names.

    The result never contains a path separator, so joining it onto a directory cannot
    escape that directory.

    Args:
        raw_name: The untrusted filename, e.g. ``uploaded_file.name``.
        default_suffix: Extension applied when the sanitized name has none.

    Returns:
        A bare filename, guaranteed non-empty and free of directory components.

    Examples:
        >>> sanitize_filename("../../etc/passwd")
        'passwd.pdf'
        >>> sanitize_filename(r"..\\..\\windows\\system32\\evil.pdf")
        'evil.pdf'
        >>> sanitize_filename("/absolute/path.pdf")
        'path.pdf'
    """
    if not raw_name or not str(raw_name).strip():
        return f"{_FALLBACK_STEM}{default_suffix}"

    name = unicodedata.normalize("NFKD", str(raw_name))
    name = name.replace("\x00", "")

    # Strip directory components under BOTH path flavours. Doing only one leaves the
    # other's separators embedded, which a later os.path.join could reinterpret.
    name = posixpath.basename(name)
    name = ntpath.basename(name)

    # Anything left that still looks like traversal is not a usable name.
    name = name.strip().lstrip(".")
    if not name:
        return f"{_FALLBACK_STEM}{default_suffix}"

    suffix = Path(name).suffix
    stem = Path(name).stem
    stem = _SAFE_CHARS.sub("_", stem).strip("._-")
    if not stem:
        stem = _FALLBACK_STEM
    stem = stem[:_MAX_STEM_LENGTH]

    # Windows reserved device names remain reserved with an extension appended.
    if stem.upper() in {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }:
        stem = f"{_FALLBACK_STEM}_{stem}"

    suffix = _SAFE_CHARS.sub("", suffix)
    if not suffix or suffix == ".":
        suffix = default_suffix
    return f"{stem}{suffix}"


def is_within_directory(candidate: Path, directory: Path) -> bool:
    """True if ``candidate`` resolves inside ``directory``. Used as a final assertion."""
    try:
        candidate.resolve().relative_to(directory.resolve())
        return True
    except (ValueError, OSError):
        return False


def safe_join(directory: Path, raw_name: str, default_suffix: str = ".pdf") -> Path:
    """Sanitize ``raw_name`` and join it onto ``directory``, verifying containment.

    Raises:
        ValueError: If the joined path would escape ``directory``. This should be
            unreachable after sanitization and exists as a defence-in-depth assertion.
    """
    directory = Path(directory)
    target = directory / sanitize_filename(raw_name, default_suffix=default_suffix)
    if not is_within_directory(target, directory):
        raise ValueError(
            f"Refusing to write outside {directory}: sanitized name from {raw_name!r} "
            f"resolved to {target}"
        )
    return target


@contextmanager
def temporary_upload_dir(prefix: str = "healthcare_rag_upload_") -> Iterator[Path]:
    """Yield a private temporary directory, removed on exit.

    Replaces the hardcoded ``/tmp`` with ``tempfile.mkdtemp``, which is cross-platform,
    creates the directory with owner-only permissions, and cannot collide between
    concurrent sessions.
    """
    with tempfile.TemporaryDirectory(prefix=prefix) as tmp:
        yield Path(tmp)
