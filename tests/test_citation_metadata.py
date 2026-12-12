from pathlib import Path

import pytest

from scripts.check_orcid import valid_orcid


@pytest.mark.parametrize(
    "value",
    [
        "0009-0004-9929-4025",
        "0009-0008-3915-7466",
        "https://orcid.org/0000-0002-1825-0097",
        "0000-0002-1694-233X",
    ],
)
def test_orcid_checksum_accepts_valid_identifiers(value):
    assert valid_orcid(value)


@pytest.mark.parametrize(
    "value",
    [
        "0009-0004-9929-4028",
        "0009000499294025",
        "0009-0004-99?9-4025",
        "0000-0002-1694-233x",
        "000９-0004-9929-4025",
        "http://orcid.org/0009-0004-9929-4025",
    ],
)
def test_orcid_checksum_rejects_invalid_identifiers(value):
    assert not valid_orcid(value)


def test_declared_orcids_are_valid():
    lines = Path("CITATION.cff").read_text(encoding="utf-8").splitlines()
    identifiers = [
        line.strip().split(maxsplit=1)[1] for line in lines if line.strip().startswith("orcid: ")
    ]
    assert set(identifiers) == {
        "https://orcid.org/0009-0004-9929-4025",
        "https://orcid.org/0009-0008-3915-7466",
    }
    assert all(valid_orcid(identifier) for identifier in identifiers)
