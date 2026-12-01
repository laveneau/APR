"""Démarrage de MPI et communicateur (cours 5, TP 11 à 13).

Avec mpi4py, ``from mpi4py import MPI`` initialise MPI (``MPI_Init_thread``) et
la fin du programme le termine (``MPI_Finalize``) : il n'y a rien à appeler.

Un programme MPI se lance avec ``mpiexec`` : ``mpiexec -n 4 python programme.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mpi4py import MPI

__all__ = ["MPI", "Communicator"]


@dataclass(frozen=True)
class Communicator:
    """Un communicateur MPI, avec le rang du processus courant et la
    taille du groupe."""

    communicator: MPI.Comm = field(
        default_factory=lambda: MPI.COMM_WORLD
    )

    @property
    def rank(self) -> int:
        """Le rang de ce processus, à partir de 0."""
        return self.communicator.Get_rank()

    @property
    def size(self) -> int:
        """Le nombre de processus."""
        return self.communicator.Get_size()
