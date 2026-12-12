"""Validate ORCID syntax and ISO 7064 MOD 11-2 checksum."""

from __future__ import annotations

import re
import sys


def valid_orcid(value: str) -> bool:
    identifier = value.removeprefix("https://orcid.org/")
    if not re.fullmatch(r"[0-9]{4}-[0-9]{4}-[0-9]{4}-[0-9]{3}[0-9X]", identifier):
        return False
    digits = identifier.replace("-", "")
    total = 0
    for digit in digits[:-1]:
        total = (total + int(digit)) * 2
    checksum = (12 - total % 11) % 11
    return digits[-1] == ("X" if checksum == 10 else str(checksum))


if __name__ == "__main__":
    if not sys.argv[1:] or not all(valid_orcid(value) for value in sys.argv[1:]):
        raise SystemExit("Supply valid ORCID identifiers.")
