"""Exercice 2 : le max-pooling.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks


class MaxPool(Pattern):
    """``result[i, f, y, x]`` est le maximum d'un carré de ``pool`` x ``pool`` valeurs de
    ``conv[i, f]``.
    """

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``conv``, ``pool`` et ``result``."""
        # TODO : écrire puis retourner le noyau, de paramètres (conv, pool, result)
        raise NotImplementedError

    def __call__(self, conv, pool, result) -> None:
        """Remplit ``result``, avec un thread par valeur.

        :param pool: le côté d'un carré de valeurs.
        """
        kernel = self.kernel()
        kernel[nb_blocks(result.size, self.threads), self.threads](conv, pool, result)


class MaxPoolWork(StudentWork):
    """Le travail de l'exercice 2, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, conv, pool, result) -> None:
        """Utilise le patron, avec 256 threads par bloc."""
        MaxPool()(conv, pool, result)
