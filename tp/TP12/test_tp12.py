"""Les tests du TP 12.

    python -m pytest            # tous les exercices
    python -m pytest -k exo2    # seulement l'exercice 2

Chaque test lance ``mpiexec`` : ne lancez pas pytest avec ``mpiexec``.
"""

from __future__ import annotations

import pytest

from opp.mpi_testing import verify_with_mpi

PROCESSES = pytest.mark.parametrize("processes", [1, 2, 4])


@PROCESSES
def test_exo1(processes):
    verify_with_mpi("exo1", processes, "--size", "200")


@PROCESSES
def test_exo2(processes):
    verify_with_mpi("exo2", processes, "--size", "200")


@PROCESSES
def test_exo3(processes):
    verify_with_mpi("exo3", processes, "--size", "200")


@PROCESSES
def test_exo4(processes):
    verify_with_mpi("exo4", processes, "--size", "200")


@PROCESSES
def test_exo5(processes):
    verify_with_mpi("exo5", processes, "--size", "200")


@PROCESSES
def test_exo6(processes):
    verify_with_mpi("exo6", processes, "--size", "200")
