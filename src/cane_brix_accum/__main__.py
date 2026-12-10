from __future__ import annotations

import os
import sys
from typing import Sequence

from .cli import main


def _resolve_argv(argv: Sequence[str] | None = None) -> list[str]:
    if argv is not None:
        return list(argv)
    raw = list(sys.argv[1:])
    if raw:
        return raw
    default_cmd = os.environ.get("CANE_BRIX_DEFAULT_CMD", "demo").strip()
    if default_cmd in ("demo", "bench", "fault-replay"):
        return [default_cmd]
    return ["demo"]


def run_entrypoint(argv: Sequence[str] | None = None) -> int:
    resolved = _resolve_argv(argv)
    return main(resolved)


if __name__ == "__main__":
    raise SystemExit(run_entrypoint())
