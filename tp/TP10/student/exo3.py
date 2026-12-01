"""Exercice 3 : la sortie d'une couche dense.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks


class DenseForward(Pattern):
    """``outputs[i, j]`` est la sortie ``j`` pour l'image ``i``."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``inputs``, ``weights`` et ``outputs``."""
        # TODO : écrire puis retourner le noyau, de paramètres (inputs, weights, outputs)
        raise NotImplementedError

    def __call__(self, inputs, weights, outputs) -> None:
        """Remplit ``outputs``, avec un thread par valeur."""
        kernel = self.kernel()
        kernel[nb_blocks(outputs.size, self.threads), self.threads](inputs, weights, outputs)


class DenseForwardWork(StudentWork):
    """Le travail de l'exercice 3, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, inputs, weights, outputs) -> None:
        """Utilise le patron, avec 256 threads par bloc."""
        DenseForward()(inputs, weights, outputs)
