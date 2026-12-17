"""The 5-class PID score alone: `probe_pid`'s `pid5`, without refitting the 7-class heads.

For a store scored by `probe_pid` before the 5-class score existed; a store scored now gets both
from the `pid` stage. Writes `pid5` beside, never over, the `pid` of the same store.

Usage:
    wcfm eval probe pid5 <run>/features/epoch100 --out pid5.json
"""

from __future__ import annotations

from .probe_pid import main as _main

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    return _main(argv, scores=("pid5",), name="pid5")
