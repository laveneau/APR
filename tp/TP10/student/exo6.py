"""Exercice 6 (bonus) : la couche ReLU.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks


class ReluForward(Pattern):
    """La sortie de ReLU."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``inputs`` et ``outputs``."""
        # TODO : écrire puis retourner le noyau, de paramètres (inputs, outputs)
        raise NotImplementedError

    def __call__(self, inputs, outputs) -> None:
        """Remplit ``outputs``, avec un thread par valeur."""
        kernel = self.kernel()
        kernel[nb_blocks(outputs.size, self.threads), self.threads](inputs, outputs)


class ReluBackward(Pattern):
    """Le gradient selon l'entrée : il vaut 0 si l'entrée est négative ou nulle."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``inputs``, ``delta`` et ``result``."""
        # TODO : écrire puis retourner le noyau, de paramètres (inputs, delta, result)
        raise NotImplementedError

    def __call__(self, inputs, delta, result) -> None:
        """Remplit ``result``, avec un thread par valeur."""
        kernel = self.kernel()
        kernel[nb_blocks(result.size, self.threads), self.threads](inputs, delta, result)


class ReluWork(StudentWork):
    """Le travail de l'exercice 6, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def forward(self, inputs, outputs) -> None:
        """Utilise le premier patron, avec 256 threads par bloc."""
        ReluForward()(inputs, outputs)

    def backward(self, inputs, delta, result) -> None:
        """Utilise le second patron, avec 256 threads par bloc."""
        ReluBackward()(inputs, delta, result)
