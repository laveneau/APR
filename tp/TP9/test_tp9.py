"""Les tests du TP 9.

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
from exo5 import Exercise5
from exo6 import Exercise6
from exo7 import Exercise7
from exo8 import Exercise8
from opp.testing import verify

#: largeur et hauteur de l'image ; la première est plus petite qu'un bloc
SIZES = pytest.mark.parametrize("width, height", [("4", "1"), ("40", "25")])
STRENGTHS = pytest.mark.parametrize("strength", ["0", "0.5", "200"])


@SIZES
def test_exo1(gpu_device, width, height):
    from student.exo1 import SplitWork

    verify(lambda output: Exercise1("1", SplitWork(), output),
           "--width", width, "--height", height, "--device", gpu_device)


@SIZES
def test_exo2(gpu_device, width, height):
    from student.exo2 import AtomicHistogramWork

    verify(lambda output: Exercise2("2", AtomicHistogramWork(), output),
           "--width", width, "--height", height, "--device", gpu_device)


@pytest.mark.parametrize("blocks", ["1", "3", "100"])
@SIZES
def test_exo3(gpu_device, width, height, blocks):
    from student.exo3 import BlockHistogramWork

    verify(lambda output: Exercise3("3", BlockHistogramWork(), output), "--blocks", blocks,
           "--width", width, "--height", height, "--device", gpu_device)


@SIZES
def test_exo4(gpu_device, width, height):
    from student.exo4 import TransformWork

    verify(lambda output: Exercise4("4", TransformWork(), output),
           "--width", width, "--height", height, "--device", gpu_device)


@SIZES
def test_exo5(gpu_device, width, height):
    from student.exo5 import EqualizerWork

    verify(lambda output: Exercise5("5", EqualizerWork(), output),
           "--width", width, "--height", height, "--device", gpu_device)


@SIZES
def test_exo6(gpu_device, width, height):
    from student.exo6 import FastEqualizerWork

    verify(lambda output: Exercise6("6", FastEqualizerWork(), output),
           "--width", width, "--height", height, "--device", gpu_device)


@STRENGTHS
@SIZES
def test_exo7(gpu_device, width, height, strength):
    from student.exo7 import BlendedEqualizerWork

    verify(lambda output: Exercise7("7", BlendedEqualizerWork(), output),
           "--strength", strength, "--width", width, "--height", height, "--device", gpu_device)


@STRENGTHS
@SIZES
def test_exo8(gpu_device, width, height, strength):
    from student.exo8 import WeightedEqualizerWork

    verify(lambda output: Exercise8("8", WeightedEqualizerWork(), output),
           "--strength", strength, "--width", width, "--height", height, "--device", gpu_device)
