"""Les tests du TP 7.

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

#: largeur et hauteur de l'image ; la première tient dans un seul carré
SIZES = [("1", "1"), ("32", "64"), ("40", "25")]
THREADS = ["1024", "256", "32"]


@pytest.mark.parametrize("width, height", SIZES)
def test_exo1(gpu_device, width, height):
    from student.exo1 import TreeReduceWork

    verify(lambda output: Exercise1("1", TreeReduceWork(), output),
           "--width", width, "--height", height, "--device", gpu_device)


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("width, height", SIZES)
def test_exo2(gpu_device, width, height, threads):
    from student.exo2 import ConsecutiveReduceWork

    verify(lambda output: Exercise2("2", ConsecutiveReduceWork(), output), "--threads", threads,
           "--width", width, "--height", height, "--device", gpu_device)


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("width, height", SIZES)
def test_exo3(gpu_device, width, height, threads):
    from student.exo3 import WarpReduceWork

    verify(lambda output: Exercise3("3", WarpReduceWork(), output), "--threads", threads,
           "--width", width, "--height", height, "--device", gpu_device)


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("width, height", SIZES)
def test_exo4(gpu_device, width, height, threads):
    from student.exo4 import CommutativeReduceWork

    verify(lambda output: Exercise4("4", CommutativeReduceWork(), output), "--threads", threads,
           "--width", width, "--height", height, "--device", gpu_device)
