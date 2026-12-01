"""Exercice 1 : filtre d'image, avec une grille à une dimension.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from filters import to_channel
from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks


@gpu.jit(device=True)
def mirror(i, size):
    """La position ``i`` ramenée dans l'image par symétrie : -1 -> 0, -2 -> 1, size -> size - 1."""
    # TODO : traiter les positions en dehors de l'image
    return i


class LinearFilter(Pattern):
    """Filtre une image, avec une grille à une dimension."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau : un pixel par thread."""
        # TODO : écrire puis retourner le noyau (une grille à une dimension, un pixel par thread)
        raise NotImplementedError

    def __call__(self, src, weights, dst, width, height, size, shift) -> None:
        """Lance le noyau, et écrit l'image filtrée dans ``dst``.

        :param weights: les ``size * size`` coefficients du filtre, ligne par ligne.
        :param shift: la somme est divisée par ``2 ** shift``.
        """
        # TODO : lancer self.kernel(), avec self.threads threads par bloc
        pass


class LinearFilterWork(StudentWork):
    """Le travail de l'exercice 1, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, src, weights, dst, width, height, size, shift) -> None:
        """Utilise le patron, avec 256 threads par bloc."""
        LinearFilter(threads=256)(src, weights, dst, width, height, size, shift)
