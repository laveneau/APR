"""Vérification d'un exercice avec pytest.

    python -m pytest            # tous les exercices
    python -m pytest -k exo2    # seulement l'exercice 2

Un exercice qui n'est pas encore écrit est ignoré (*skipped*).
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from opp.exercise import Exercise, StudentWork, configure

__all__ = ["verify"]


def verify(build: Callable[[Callable[[str], None]], Exercise[StudentWork]], *options: str) -> None:
    """Vérifie l'exercice avec ces options de la ligne de commande.

    ``build(output)`` construit l'exercice, qui écrit ses messages avec ``output``.
    """
    messages: list[str] = []
    exercise = build(messages.append)
    configure(exercise, options)
    if not exercise.student.is_implemented():
        pytest.skip(f"l'exercice {exercise.name} n'est pas encore écrit")
    assert exercise.evaluate(verbose=False), "\n".join(messages)
