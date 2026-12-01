"""Partie commune des exercices : des matrices réparties par blocs sur un tore."""

from __future__ import annotations

import math
from abc import abstractmethod

from grid_data import block_at, indices, left_matrix, right_matrix
from opp.comparison import CloseValues, array_problem
from opp.mpi import Torus
from opp.mpi_exercise import MpiCase, MpiExercise


class BlockValues(CloseValues):
    """Compare deux blocs de ``width`` colonnes, avec une petite erreur permise."""

    def __init__(self, width):
        super().__init__("Dans le bloc, ligne {}, colonne {}", 1e-8)
        self._width = width

    def place(self, index):
        """La ligne et la colonne de cette valeur, dans le bloc."""
        return self._place.format(*divmod(index, self._width))


def block_problem(result, expected):
    """Vérifie le type et la taille d'un bloc, puis ses valeurs."""
    return array_problem(result, expected, BlockValues(expected.shape[1]))


class GridExercise(MpiExercise):
    """La taille est arrondie : tous les blocs d'une matrice ont la même taille."""

    size = 1536
    #: la taille des blocs des autres cas
    shapes = ((1, 1), (2, 3))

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
        """La taille des matrices, une fois arrondie."""
        size = self.block_side() * self.grid_width()
        return f"matrices de {size} x {size} réels"

    def grid_width(self):
        """Le nombre de processus sur une ligne de la grille."""
        return math.isqrt(self.comm.Get_size())

    def block_side(self):
        """Le côté d'un bloc, qui vaut au moins 1."""
        return max(1, math.ceil(self.size / self.grid_width()))

    def main_case(self, comm):
        """La taille choisie, une fois arrondie."""
        side = self.block_side()
        return self.case(Torus.build(comm), "principal", (side, side))

    def other_cases(self, comm):
        """De petits blocs, de plusieurs formes."""
        for shape in self.shapes:
            height, width = shape
            yield self.case(Torus.build(comm), f"blocs de {height} x {width}", shape)

    @abstractmethod
    def case(self, torus, name, shape) -> MpiCase:
        """Un cas, avec des blocs de taille ``shape``."""


class ProductExercise(GridExercise):
    """Produit de deux matrices carrées."""

    shapes = ((1, 1), (5, 5))

    def case(self, torus, name, shape):
        """Compare le bloc de C de ce processus au produit de NumPy."""
        a = block_at(left_matrix, torus.row, torus.column, shape)
        b = block_at(right_matrix, torus.row, torus.column, shape)
        side = shape[0]
        everything = indices(0, side * torus.width)
        expected = (left_matrix(indices(torus.row, side), everything)
                    @ right_matrix(everything, indices(torus.column, side)))
        return MpiCase(name, {"votre programme": lambda: self.student(torus, a, b)},
                       lambda result: block_problem(result, expected))
