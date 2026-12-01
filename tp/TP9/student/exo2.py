"""Exercice 2 : un histogramme avec des opérations atomiques en mémoire globale.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import unigpu as gpu

from levels import LEVELS
from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks


class GlobalHistogram(Pattern):
    """Compte chaque valeur directement en mémoire globale."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``value`` et ``histogram``."""
        # TODO : écrire puis retourner le noyau, de paramètres (value, histogram)
        raise NotImplementedError

    def __call__(self, value, histogram) -> None:
        """Remet l'histogramme à zéro, puis lance un thread par valeur."""
        gpu.to_device(np.zeros(LEVELS, np.uint32), to=histogram)  # remise à zéro
        count = self.kernel()
        count[nb_blocks(value.size, self.threads), self.threads](value, histogram)


class AtomicHistogramWork(StudentWork):
    """Le travail de l'exercice 2, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, value, histogram) -> None:
        """Utilise le patron, avec 256 threads par bloc."""
        GlobalHistogram()(value, histogram)
