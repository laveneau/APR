"""Les tests du TP 10.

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
from exo6 import Exercise6
from exo7 import Exercise7
from opp.testing import verify

IMAGES = pytest.mark.parametrize("images", ["1", "3"])


@IMAGES
def test_exo1(gpu_device, images):
    from student.exo1 import ConvReluWork

    verify(lambda output: Exercise1("1", ConvReluWork(), output),
           "--images", images, "--device", gpu_device)


@IMAGES
def test_exo2(gpu_device, images):
    from student.exo2 import MaxPoolWork

    verify(lambda output: Exercise2("2", MaxPoolWork(), output),
           "--images", images, "--device", gpu_device)


@IMAGES
def test_exo3(gpu_device, images):
    from student.exo3 import DenseForwardWork

    verify(lambda output: Exercise3("3", DenseForwardWork(), output),
           "--images", images, "--device", gpu_device)


def test_exo4():
    from student.exo4 import NetworkWork

    verify(lambda output: Exercise4("4", NetworkWork(), output))


@IMAGES
def test_exo6(gpu_device, images):
    from student.exo6 import ReluWork

    verify(lambda output: Exercise6("6", ReluWork(), output),
           "--images", images, "--device", gpu_device)


@IMAGES
def test_exo7(gpu_device, images):
    from student.exo7 import DenseBackwardWork

    verify(lambda output: Exercise7("7", DenseBackwardWork(), output),
           "--images", images, "--device", gpu_device)
