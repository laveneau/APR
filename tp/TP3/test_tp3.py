"""Les tests du TP 3.

    python -m pytest            # tous les exercices
    python -m pytest -k exo2    # seulement l'exercice 2

Un exercice qui n'est pas encore écrit est ignoré (skipped).
"""

from __future__ import annotations

import pytest

import exo1
import exo2
import exo3
from opp.pram.work import student_folder
from opp.testing import verify

SIZES = ["1", "2", "3", "8", "32", "37", "256"]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("variant", ["1", "2", "3"])
def test_exo1(variant, size):
    verify(lambda output: exo1.exercise(student_folder(), output=output),
           "--variant", variant, "--size", size)


@pytest.mark.parametrize("size", SIZES)
def test_exo2(size):
    verify(lambda output: exo2.exercise(student_folder(), output=output), "--size", size)


@pytest.mark.parametrize("size, processors", [
    ("1", "1"), ("3", "8"), ("8", "8"), ("37", "1"), ("37", "5"), ("37", "8"),
    ("256", "8"), ("256", "32"), ("1000", "16"),
])
def test_exo3(size, processors):
    verify(lambda output: exo3.exercise(student_folder(), output=output),
           "--size", size, "--processors", processors)
