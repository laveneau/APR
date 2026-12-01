"""Le chronomètre des programmes MPI (TP 11 à 13)."""

from __future__ import annotations

from mpi4py import MPI

__all__ = ["MpiChrono"]


class MpiChrono:
    """Mesure la durée du processus le plus lent.

    Tous les processus l'utilisent : ils s'attendent avant de partir, puis avant
    d'arrêter le chronomètre.
    """

    def __init__(self, comm: MPI.Comm) -> None:
        self._comm = comm
        self._start = self._stop = 0.0

    def start(self) -> None:
        """Attend tous les processus, puis démarre la mesure."""
        self._comm.Barrier()
        self._start = MPI.Wtime()

    def stop(self) -> None:
        """Attend tous les processus, puis termine la mesure."""
        self._comm.Barrier()
        self._stop = MPI.Wtime()

    def elapsed_milliseconds(self) -> float:
        """La durée mesurée, en millisecondes."""
        return 1e3 * (self._stop - self._start)
