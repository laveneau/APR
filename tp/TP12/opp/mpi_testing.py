"""Vérification d'un exercice MPI avec pytest.

    python -m pytest            # tous les exercices
    python -m pytest -k exo2    # seulement l'exercice 2

Un exercice qui n'est pas encore écrit est ignoré (*skipped*).
"""

from __future__ import annotations

import pytest

from opp.exercise import NOT_WRITTEN
from opp.mpi_launch import launch

__all__ = ["verify_with_mpi"]


def verify_with_mpi(module: str, processes: int, *options: str) -> None:
    """Lance l'exercice sur ce nombre de processus, avec ces options."""
    result = launch(processes, "-m", module, *options)
    if NOT_WRITTEN in result.stdout:
        pytest.skip(result.stdout.strip())
    assert result.returncode == 0, result.stdout + result.stderr
