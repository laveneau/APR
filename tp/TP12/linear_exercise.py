"""Partie commune des exercices : des données réparties par lignes sur un anneau."""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from linear_data import full_rows, lower_rows, vector
from opp.comparison import CloseValues, array_problem
from opp.mpi import Communicator, Ring
from opp.mpi_exercise import MpiCase, MpiExercise


def ring_on(comm):
    """L'anneau formé par tous les processus de ``comm``."""
    return Ring(Communicator(comm))


def multiple(size, divisor):
    """Le plus petit multiple non nul de ``divisor`` supérieur ou égal à ``size``."""
    return max(1, -(-size // divisor)) * divisor


def block_of(ring, size):
    """Les indices du bloc de ce processus, parmi ``size`` indices."""
    length = size // ring.size
    return np.arange(ring.rank * length, (ring.rank + 1) * length)


def read_only(array):
    """Interdit de modifier ce tableau : une mesure utilise plusieurs fois les données."""
    array.flags.writeable = False
    return array


def vector_problem(result, expected, place):
    """Vérifie un tableau, avec une petite erreur permise."""
    return array_problem(result, expected, CloseValues(place, 1e-8))


class LinearExercise(MpiExercise):
    """Les tailles sont arrondies : chaque processus a le même nombre de lignes."""

    size = 4096

    def add_arguments(self, parser):
        """Ajoute le choix de la taille."""
        super().add_arguments(parser)
        parser.add_argument("--size", type=int, default=self.size,
                            help="nombre de lignes et de colonnes (arrondi si besoin)")

    def read_arguments(self, arguments):
        """Retient aussi cette taille."""
        super().read_arguments(arguments)
        self.size = arguments.size

    def describe(self):
        """La taille de la matrice, une fois arrondie."""
        size = self.rounded(self.comm, self.size)
        return f"matrice de {size} x {size} réels"

    def rounded(self, comm, size):
        """Un multiple du nombre de processus, à partir de cette taille."""
        return multiple(size, comm.Get_size())

    def main_case(self, comm):
        """La taille choisie, une fois arrondie."""
        return self.case(comm, "principal", self.rounded(comm, self.size))

    def other_cases(self, comm):
        """De petites tailles."""
        for size in (1, 30):
            size = self.rounded(comm, size)
            yield self.case(comm, f"taille {size}", size)

    @abstractmethod
    def case(self, comm, name, size) -> MpiCase:
        """Un cas, avec ``size`` colonnes."""


class ProductExercise(LinearExercise):
    """Produit d'une matrice par un vecteur."""

    def other_cases(self, comm):
        """De petites tailles, puis une matrice qui n'est pas carrée."""
        yield from super().other_cases(comm)
        # deux fois plus de lignes que de colonnes
        size = self.rounded(comm, 10)
        yield self.case(comm, f"{2 * size} lignes et {size} colonnes", size, 2 * size)

    def case(self, comm, name, size, height=None):
        """Compare le bloc de Y de ce processus au produit de NumPy."""
        ring = ring_on(comm)
        rows = read_only(full_rows(block_of(ring, height or size), size))
        x_block = read_only(vector(block_of(ring, size)))
        expected = rows @ vector(np.arange(size))
        return MpiCase(name, {"votre programme": lambda: self.student(ring, rows, x_block)},
                       lambda result: vector_problem(result, expected, "Y[{}] de ce bloc"))


class SolverExercise(LinearExercise):
    """Système triangulaire, avec un bloc de lignes par processus."""

    def case(self, comm, name, size):
        """Vérifie le bloc de X de ce processus, dont on connaît les valeurs."""
        ring = ring_on(comm)
        mine = block_of(ring, size)
        rows = read_only(lower_rows(mine, size))
        b_block = read_only(rows @ vector(np.arange(size)))
        expected = vector(mine)
        return MpiCase(name, {"votre programme": lambda: self.student(ring, rows, b_block)},
                       lambda result: vector_problem(result, expected, "X[{}] de ce bloc"))
