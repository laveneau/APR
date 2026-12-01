"""Les patrons fournis : ``scan.pram`` et ``reduce.pram``."""

from __future__ import annotations

from pathlib import Path

from opp.pram.work import PramWork

FOLDER = Path(__file__).resolve().parent


def scan() -> PramWork:
    """Le scan de ``scan.pram``, à donner à un algorithme."""
    return PramWork(FOLDER / "scan.pram")


def reduce() -> PramWork:
    """La réduction de ``reduce.pram``, à donner à un algorithme."""
    return PramWork(FOLDER / "reduce.pram")
