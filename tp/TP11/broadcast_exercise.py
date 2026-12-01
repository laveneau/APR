"""Partie commune des exercices 3 et 4 : diffuser un tableau sur l'anneau."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Mapping

import numpy as np

from opp.comparison import Comparison
from opp.mpi import Ring
from opp.mpi_exercise import MpiCase
from ring_exercise import SizedExercise, ring_of

#: une diffusion : l'anneau, le processus qui a le message, et le tableau à remplir
Broadcast = Callable[[Ring, int, np.ndarray], None]


class BroadcastExercise(SizedExercise):
    """Vérifie une ou plusieurs diffusions du même message."""

    def describe(self):
        """La taille du message."""
        return f"{self.size} entiers de 4 octets"

    @abstractmethod
    def broadcasts(self) -> Mapping[str, Broadcast]:
        """Les diffusions à mesurer, avec leur nom."""

    def other_broadcasts(self) -> Mapping[str, Broadcast]:
        """Les diffusions à essayer dans les autres cas."""
        return self.broadcasts()

    def main_case(self, comm):
        """La diffusion depuis le processus 0, qui est mesurée."""
        return self.case(comm, "principal", 0, self.size, self.broadcasts())

    def other_cases(self, comm):
        """De petits messages, qui partent de différents processus."""
        last = comm.Get_size() - 1
        for root, size in [(last, 10), (last // 2, 1000), (0, 1)]:
            yield self.case(comm, f"{size} entier(s), départ du processus {root}",
                            root, size, self.other_broadcasts())

    def case(self, comm, name, root, size, broadcasts):
        """Vérifie que chaque processus a reçu tout le message."""
        ring = ring_of(comm)
        message = np.arange(size, dtype=np.int32)

        def launch(broadcast):
            # chaque diffusion a son tableau : elle ne profite pas de la précédente
            buffer = message.copy() if ring.rank == root else np.full_like(message, -1)

            def run():
                broadcast(ring, root, buffer)
                return buffer

            return run

        return MpiCase(name, {title: launch(broadcast) for title, broadcast
                              in broadcasts.items()},
                       lambda buffer: Comparison().problem(buffer, message))
