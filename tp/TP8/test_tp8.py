"""Les tests du TP 8.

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
from opp.testing import verify

THREADS = pytest.mark.parametrize("threads", ["256", "64", "32"])


@THREADS
def test_exo1(gpu_device, threads):
    from student.exo1 import NaiveScanWork

    verify(lambda output: Exercise1("1", NaiveScanWork(), output),
           "--threads", threads, "--device", gpu_device)


@THREADS
def test_exo2(gpu_device, threads):
    from student.exo2 import CourseScanWork

    verify(lambda output: Exercise2("2", CourseScanWork(), output),
           "--threads", threads, "--device", gpu_device)


@THREADS
def test_exo3(gpu_device, threads):
    from student.exo3 import PartitionWork

    verify(lambda output: Exercise3("3", PartitionWork(), output),
           "--threads", threads, "--device", gpu_device)


@THREADS
def test_exo4(gpu_device, threads):
    from student.exo4 import RadixSortWork

    verify(lambda output: Exercise4("4", RadixSortWork(), output),
           "--threads", threads, "--device", gpu_device)


@THREADS
def test_exo5(gpu_device, threads):
    from student.exo5 import WarpScanWork

    verify(lambda output: Exercise5("5", WarpScanWork(), output),
           "--threads", threads, "--device", gpu_device)
