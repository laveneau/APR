"""Topologies MPI du cours 5 (mpi4py) : anneaux et tore.

Installation : ``pip install mpi4py mpich`` (ou ``impi-rt`` sous Windows)
fournit MPI et la commande ``mpiexec`` dans l'environnement virtuel.
"""

from opp.mpi.base import MPI, Communicator
from opp.mpi.ring import BidirRing, Direction, Ring
from opp.mpi.torus import Torus, TorusDirection

__all__ = [
    "MPI",
    "BidirRing",
    "Communicator",
    "Direction",
    "Ring",
    "Torus",
    "TorusDirection",
]
