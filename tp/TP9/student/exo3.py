"""Exercice 3 : un histogramme par bloc, en mémoire partagée.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import unigpu as gpu

from levels import LEVELS
from opp.exercise import StudentWork
from opp.gpu import Pattern


class SharedHistogram(Pattern):
    """Chaque bloc compte une partie des valeurs en mémoire partagée."""

    def __init__(self, blocks) -> None:
        super().__init__()
        self.blocks = blocks

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``value`` et ``histogram``."""
        # TODO : écrire puis retourner le noyau, de paramètres (value, histogram)
        # Mémoire partagée : shared = gpu.shared.array(LEVELS, np.uint32)
        raise NotImplementedError

    def __call__(self, value, histogram) -> None:
        """Remet l'histogramme à zéro, puis lance ``blocks`` blocs."""
        gpu.to_device(np.zeros(LEVELS, np.uint32), to=histogram)  # remise à zéro
        count = self.kernel()
        count[self.blocks, self.threads](value, histogram)


class BlockHistogramWork(StudentWork):
    """Le travail de l'exercice 3, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, value, histogram, blocks) -> None:
        """Utilise le patron, avec ce nombre de blocs."""
        SharedHistogram(blocks)(value, histogram)
