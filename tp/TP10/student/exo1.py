"""Exercice 1 : la convolution, puis ReLU.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks


class ConvRelu(Pattern):
    """Applique chaque filtre 3 x 3 à chaque image, puis remplace les valeurs négatives par 0.

    ``result[i, f, y, x]`` utilise la fenêtre de l'image ``i`` dont le coin est en (y, x).
    """

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``images``, ``filters`` et ``result``."""
        # TODO : écrire puis retourner le noyau, de paramètres (images, filters, result)
        raise NotImplementedError

    def __call__(self, images, filters, result) -> None:
        """Remplit ``result``, avec un thread par valeur."""
        kernel = self.kernel()
        kernel[nb_blocks(result.size, self.threads), self.threads](images, filters, result)


class ConvReluWork(StudentWork):
    """Le travail de l'exercice 1, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, images, filters, result) -> None:
        """Utilise le patron, avec 256 threads par bloc."""
        ConvRelu()(images, filters, result)
