"""Exercice 7 (bonus) : le gradient d'une couche dense selon son entrée.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks


class DenseBackward(Pattern):
    """``result[i, k]`` est le gradient selon l'entrée ``k`` pour l'image ``i``."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``delta``, ``weights`` et ``result``."""
        # TODO : écrire puis retourner le noyau, de paramètres (delta, weights, result)
        raise NotImplementedError

    def __call__(self, delta, weights, result) -> None:
        """Remplit ``result``, avec un thread par valeur."""
        kernel = self.kernel()
        kernel[nb_blocks(result.size, self.threads), self.threads](delta, weights, result)


class DenseBackwardWork(StudentWork):
    """Le travail de l'exercice 7, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, delta, weights, result) -> None:
        """Utilise le patron, avec 256 threads par bloc."""
        DenseBackward()(delta, weights, result)
