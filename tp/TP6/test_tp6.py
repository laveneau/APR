"""Les tests du TP 6.

    python -m pytest            # tous les exercices
    python -m pytest -k exo2    # seulement l'exercice 2

Un exercice qui n'est pas encore écrit est ignoré (skipped).
"""

from __future__ import annotations

import pytest

from exo1 import Exercise1
from exo2 import Exercise2
from exo3 import Exercise3
from opp.testing import verify

#: largeur et hauteur de l'image, puis taille du filtre
CASES = [("1", "1", "1"), ("31", "17", "3"), ("40", "25", "5")]


@pytest.mark.parametrize("width, height, size", CASES)
def test_exo1(gpu_device, width, height, size):
    from student.exo1 import LinearFilterWork

    verify(lambda output: Exercise1("1", LinearFilterWork(), output), "--size", size,
           "--width", width, "--height", height, "--device", gpu_device)


@pytest.mark.parametrize("width, height, size", CASES)
def test_exo2(gpu_device, width, height, size):
    from student.exo2 import BlockFilterWork

    verify(lambda output: Exercise2("2", BlockFilterWork(), output), "--size", size,
           "--width", width, "--height", height, "--device", gpu_device)


@pytest.mark.parametrize("width, height, size", CASES)
def test_exo3(gpu_device, width, height, size):
    from student.exo3 import SeparableFilterWork

    verify(lambda output: Exercise3("3", SeparableFilterWork(), output), "--size", size,
           "--width", width, "--height", height, "--device", gpu_device)
