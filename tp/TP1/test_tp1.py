"""Les tests du TP 1.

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

THREADS = ["1", "2", "8"]


@pytest.mark.parametrize("threads", THREADS)
def test_exo1(threads):
    from student.exo1 import HelloThreads

    verify(lambda output: Exercise1("1", HelloThreads(), output), "--threads", threads)


@pytest.mark.parametrize("threads", THREADS)
def test_exo2(threads):
    from student.exo2 import PiWithCells

    verify(lambda output: Exercise2("2", PiWithCells(), output),
           "--threads", threads, "--terms", "4096", "--tries", "1")


@pytest.mark.parametrize("threads", THREADS)
def test_exo3(threads):
    from student.exo3 import PiWithLock

    verify(lambda output: Exercise3("3", PiWithLock(), output),
           "--threads", threads, "--terms", "4096", "--tries", "1")


@pytest.mark.parametrize("threads", THREADS)
def test_exo4(threads):
    from student.exo4 import PiWithMonitor

    verify(lambda output: Exercise4("4", PiWithMonitor(), output),
           "--threads", threads, "--terms", "4096", "--tries", "1")


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("start, end", [(1, 1), (1, 3), (3, 3), (90, 110), (1, 2000)])
def test_exo5(threads, start, end):
    from student.exo5 import TwinPrimes

    verify(lambda output: Exercise5("5", TwinPrimes(), output),
           "--threads", threads, "--start", str(start), "--end", str(end))
