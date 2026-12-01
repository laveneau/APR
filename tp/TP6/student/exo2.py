"""Exercice 2 : le même filtre, avec une grille à deux dimensions.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from filters import to_channel
from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks
from student.exo1 import mirror


class BlockFilter(Pattern):
    """Filtre une image, avec une grille à deux dimensions."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau : le thread (x, y) calcule le pixel (x, y)."""
        # TODO : écrire puis retourner le noyau, avec « x, y = gpu.grid(2) »
        raise NotImplementedError

    def __call__(self, src, weights, dst, width, height, size, shift, shape) -> None:
        """Lance le noyau, et écrit l'image filtrée dans ``dst``.

        :param weights: les ``size * size`` coefficients du filtre, ligne par ligne.
        :param shift: la somme est divisée par ``2 ** shift``.
        :param shape: la largeur et la hauteur d'un bloc.
        """
        # TODO : lancer self.kernel()[(blocs en x, blocs en y), shape](...)
        # shape est le couple (largeur, hauteur) d'un bloc
        pass


class BlockFilterWork(StudentWork):
    """Le travail de l'exercice 2, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, src, weights, dst, width, height, size, shift, shape) -> None:
        """Utilise le patron, avec des blocs de cette forme."""
        BlockFilter()(src, weights, dst, width, height, size, shift, shape)
