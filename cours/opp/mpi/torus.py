"""Topologie en tore (grille torique) de ``n x n`` processus (cours 5, TP 13).

Le tore est **composé** de deux anneaux bidirectionnels : celui de la ligne du
processus et celui de sa colonne, obtenus en découpant le communicateur avec
``Split`` (une couleur par ligne, puis une par colonne). Le processus de rang
``q`` est en ligne ``q // n`` et en colonne ``q % n``.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

from mpi4py import MPI

from opp.mpi.base import Communicator
from opp.mpi.ring import BidirRing, Direction

__all__ = ["Torus", "TorusDirection"]


class Axis(Enum):
    """Les deux anneaux d'un processus."""

    ROW = "ligne"
    COLUMN = "colonne"


class TorusDirection(Enum):
    """Les quatre voisins d'un processus du tore."""

    WEST = (Axis.ROW, Direction.PREVIOUS)
    EAST = (Axis.ROW, Direction.NEXT)
    NORTH = (Axis.COLUMN, Direction.PREVIOUS)
    SOUTH = (Axis.COLUMN, Direction.NEXT)


class Torus:
    """Tore de processus : un anneau par ligne et un par colonne.

    Utilisez :meth:`build` pour le construire à partir d'un
    communicateur.
    """

    def __init__(
        self,
        communicator: Communicator,
        row_ring: BidirRing,
        column_ring: BidirRing,
    ) -> None:
        self.communicator = communicator
        self.row_ring = row_ring
        self.column_ring = column_ring
        self._rings = {Axis.ROW: row_ring, Axis.COLUMN: column_ring}
        self.width = row_ring.size

    @staticmethod
    def build(comm: MPI.Comm = MPI.COMM_WORLD) -> Torus:
        """Construit le tore ; le nombre de processus doit être un
        carré."""
        communicator = Communicator(comm)
        side = math.isqrt(communicator.size)
        if side * side != communicator.size:
            raise ValueError(
                f"le nombre de processus ({communicator.size}) "
                "doit être un carré"
            )
        row, column = divmod(communicator.rank, side)
        # rang dans la ligne = colonne
        row_comm = comm.Split(color=row, key=column)
        # rang dans la colonne = ligne
        column_comm = comm.Split(color=column, key=row)
        return Torus(
            communicator,
            BidirRing(Communicator(row_comm)),
            BidirRing(Communicator(column_comm)),
        )

    @property
    def row(self) -> int:
        """Numéro de la ligne du processus (son rang dans l'anneau de
        colonne)."""
        return self.column_ring.rank

    @property
    def column(self) -> int:
        """Numéro de la colonne du processus (son rang dans l'anneau de
        ligne)."""
        return self.row_ring.rank

    def _ring(
        self, direction: TorusDirection
    ) -> tuple[BidirRing, Direction]:
        """L'anneau qui va dans cette direction, et son sens."""
        axis, ring_direction = direction.value
        return self._rings[axis], ring_direction

    def send(
        self, message: Any, direction: TorusDirection, tag: int = 0
    ) -> None:
        """Envoie au voisin ``direction``."""
        ring, ring_direction = self._ring(direction)
        ring.send(message, tag, ring_direction)

    def recv(
        self, message: Any, direction: TorusDirection, tag: int = 0
    ) -> MPI.Status:
        """Reçoit depuis le voisin ``direction``."""
        ring, ring_direction = self._ring(direction)
        return ring.recv(message, tag, ring_direction)

    def isend(
        self, message: Any, direction: TorusDirection, tag: int = 0
    ) -> MPI.Request:
        """Commence un envoi au voisin qui est dans cette direction."""
        ring, ring_direction = self._ring(direction)
        return ring.isend(message, tag, ring_direction)

    def irecv(
        self, message: Any, direction: TorusDirection, tag: int = 0
    ) -> MPI.Request:
        """Commence une réception depuis cette direction."""
        ring, ring_direction = self._ring(direction)
        return ring.irecv(message, tag, ring_direction)
