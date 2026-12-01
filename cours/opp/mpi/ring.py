"""Topologies en anneau (cours 5, TP 11 et 12).

* :class:`Ring` -- anneau unidirectionnel : on envoie au suivant, on reçoit du
  précédent, et rien d'autre ;
* :class:`BidirRing` -- anneau bidirectionnel : on choisit la direction.

**Principe de substitution de Liskov.** Dans la version précédente du cours,
``BidirRing`` héritait de ``Ring`` mais changeait la signature de ``send`` et
``recv`` (direction obligatoire) : un algorithme écrit pour un ``Ring`` cassait
avec un ``BidirRing``. Ici, la direction est un paramètre *optionnel*, dont la
valeur par défaut est le sens de l'anneau unidirectionnel : un ``BidirRing``
peut remplacer un ``Ring`` partout.

Les messages sont des tableaux NumPy (qui donnent le nombre et le type des
éléments) : ce sont les méthodes « majuscules » de mpi4py (``Send``, ``Recv``),
sans sérialisation, donc rapides.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any

from mpi4py import MPI

from opp.mpi.base import Communicator

__all__ = ["BidirRing", "Direction", "Ring"]


class Direction(IntEnum):
    """Direction dans un anneau bidirectionnel."""

    PREVIOUS = -1  # vers le (ou depuis le) processeur précédent
    NEXT = 1  # vers le (ou depuis le) processeur suivant


class Ring:
    """Anneau unidirectionnel formé des processus d'un communicateur.

    Le processus ``q`` envoie au processus ``q+1`` et reçoit du processus
    ``q-1`` (modulo ``p``).
    """

    def __init__(
        self, communicator: Communicator | None = None
    ) -> None:
        communicator = communicator or Communicator()
        self.communicator = communicator
        self.rank = communicator.rank
        self.size = communicator.size
        self.next = (self.rank + 1) % self.size
        self.previous = (self.rank - 1) % self.size

    @property
    def comm(self) -> MPI.Comm:
        """Le communicateur de mpi4py, pour les appels directs."""
        return self.communicator.communicator

    def send(self, message: Any, tag: int = 0) -> None:
        """Envoie ``message`` au suivant (bloquant)."""
        self.comm.Send(message, self.next, tag)

    def recv(self, message: Any, tag: int = 0) -> MPI.Status:
        """Reçoit dans ``message`` depuis le précédent (bloquant)."""
        status = MPI.Status()
        self.comm.Recv(message, self.previous, tag, status)
        return status

    def isend(self, message: Any, tag: int = 0) -> MPI.Request:
        """Envoi asynchrone au suivant ; attendre la fin avec
        ``request.Wait()``."""
        return self.comm.Isend(message, self.next, tag)

    def irecv(self, message: Any, tag: int = 0) -> MPI.Request:
        """Réception asynchrone depuis le précédent."""
        return self.comm.Irecv(message, self.previous, tag)

    def barrier(self) -> None:
        """Attend que tous les processus de l'anneau soient arrivés."""
        self.comm.Barrier()


class BidirRing(Ring):
    """Anneau bidirectionnel : envoi et réception dans les deux sens.

    Sans direction, ``send`` va vers le suivant et ``recv`` vient du
    précédent, comme dans un :class:`Ring`.
    """

    def neighbour(self, direction: Direction) -> int:
        """Le rang du voisin qui est dans cette direction."""
        return (
            self.next if direction is Direction.NEXT else self.previous
        )

    def send(
        self, message: Any, tag: int = 0,
        direction: Direction = Direction.NEXT,
    ) -> None:
        """Envoie un message au voisin choisi (bloquant)."""
        self.comm.Send(message, self.neighbour(direction), tag)

    def recv(
        self, message: Any, tag: int = 0,
        direction: Direction = Direction.PREVIOUS,
    ) -> MPI.Status:
        """Reçoit un message du voisin choisi (bloquant)."""
        status = MPI.Status()
        self.comm.Recv(message, self.neighbour(direction), tag, status)
        return status

    def isend(
        self, message: Any, tag: int = 0,
        direction: Direction = Direction.NEXT,
    ) -> MPI.Request:
        """Commence un envoi ; ``wait()`` attend sa fin."""
        return self.comm.Isend(message, self.neighbour(direction), tag)

    def irecv(
        self, message: Any, tag: int = 0,
        direction: Direction = Direction.PREVIOUS,
    ) -> MPI.Request:
        """Commence une réception ; ``wait()`` attend sa fin."""
        return self.comm.Irecv(message, self.neighbour(direction), tag)
