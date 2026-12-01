"""Exercice 3 : filtre séparable, en deux passes.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from filters import to_channel
from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks
from student.exo1 import mirror


class SeparableFilter(Pattern):
    """Filtre une image en deux passes : les lignes, puis les colonnes."""

    SHAPE = (32, 8)  # (largeur, hauteur) des blocs

    @staticmethod
    @cache
    def kernel():
        """Les deux noyaux : la passe horizontale et la passe verticale."""
        # TODO : écrire les deux noyaux, puis les retourner : return horizontal, vertical
        raise NotImplementedError

    def __call__(self, src, row, column, temporary, dst, width, height, size, shift) -> None:
        """Lance les deux passes, et écrit l'image filtrée dans ``dst``.

        :param row: les ``size`` coefficients de la première passe.
        :param column: les ``size`` coefficients de la seconde passe.
        :param temporary: reçoit le résultat de la première passe, trois valeurs
            par pixel.
        :param shift: la somme finale est divisée par ``2 ** shift``.
        """
        # TODO : src -> temporary avec row, puis temporary -> dst avec column
        pass


class SeparableFilterWork(StudentWork):
    """Le travail de l'exercice 3, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, src, row, column, temporary, dst, width, height, size, shift) -> None:
        """Utilise le patron, avec des blocs de forme ``SHAPE``."""
        SeparableFilter()(src, row, column, temporary, dst, width, height, size, shift)
