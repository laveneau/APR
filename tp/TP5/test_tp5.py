"""Les tests du TP 5.

    python -m pytest            # tous les exercices
    python -m pytest -k exo2    # seulement l'exercice 2

Un exercice qui n'est pas encore écrit est ignoré (skipped).
"""

from __future__ import annotations

import pytest

from exo1 import Exercise1
from exo2 import Exercise2
from exo3 import Exercise3
from exo4 import Exercise4
from opp.testing import verify

#: largeur et hauteur ; la dernière taille est un multiple de la taille des blocs
SIZES = [("1", "1"), ("31", "17"), ("100", "75"), ("128", "64")]


@pytest.mark.parametrize("width, height", SIZES)
def test_exo1(gpu_device, width, height):
    from student.exo1 import UnaryMapWork

    verify(lambda output: Exercise1("1", UnaryMapWork(), output),
           "--width", width, "--height", height, "--device", gpu_device)


@pytest.mark.parametrize("width, height", SIZES)
def test_exo2(gpu_device, width, height):
    from student.exo2 import BinaryMapWork

    verify(lambda output: Exercise2("2", BinaryMapWork(), output),
           "--width", width, "--height", height, "--device", gpu_device)


@pytest.mark.parametrize("width, height", SIZES)
def test_exo3(gpu_device, width, height):
    from student.exo3 import GatherWork

    verify(lambda output: Exercise3("3", GatherWork(), output),
           "--width", width, "--height", height, "--device", gpu_device)


@pytest.mark.parametrize("width, height", SIZES)
def test_exo4(gpu_device, width, height):
    from student.exo4 import ScatterWork

    verify(lambda output: Exercise4("4", ScatterWork(), output),
           "--width", width, "--height", height, "--device", gpu_device)
