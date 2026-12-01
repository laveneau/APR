"""Les tests du TP 2.

    python -m pytest            # tous les exercices
    python -m pytest -k exo2    # seulement l'exercice 2

Un exercice qui n'est pas encore écrit est ignoré (skipped).
"""

from __future__ import annotations

import pytest

import exo1
import exo2
import exo3
import exo4
from opp.pram.work import student_folder
from opp.testing import verify

SIZES = ["1", "2", "3", "8", "32", "37", "256"]


@pytest.mark.parametrize("size", SIZES)
def test_exo1(size):
    verify(lambda output: exo1.exercise(student_folder(), output=output), "--size", size)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("variant", ["1", "2"])
def test_exo2(variant, size):
    verify(lambda output: exo2.exercise(student_folder(), output=output),
           "--variant", variant, "--size", size)


@pytest.mark.parametrize("seed", ["1", "2", "3", "4"])
@pytest.mark.parametrize("size", SIZES)
def test_exo3(size, seed):
    verify(lambda output: exo3.exercise(student_folder(), output=output),
           "--size", size, "--seed", seed)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("variant", ["1", "2", "3", "4"])
def test_exo4(variant, size):
    verify(lambda output: exo4.exercise(student_folder(), output=output),
           "--variant", variant, "--size", size)
