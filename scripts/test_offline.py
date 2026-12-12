#!/usr/bin/env python3
"""Run pytest with outbound Python networking disabled for the full suite."""

from __future__ import annotations

import socket
import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest


def main() -> int:
    with ExitStack() as stack:
        for target, name in (
            (socket.socket, "connect"),
            (socket.socket, "connect_ex"),
            (socket, "create_connection"),
            (socket, "getaddrinfo"),
        ):
            stack.enter_context(
                patch.object(
                    target,
                    name,
                    side_effect=AssertionError(
                        "Python network access is disabled in offline tests."
                    ),
                )
            )
        return pytest.main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
