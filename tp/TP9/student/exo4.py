"""Exercice 4 : la table de l'égalisation, avec un SCAN dans un seul bloc.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import unigpu as gpu

from levels import LEVELS
from opp.exercise import StudentWork


class EqualizationTransform:
    """Calcule T(l) = 255 r(l) / n, où n est la somme de l'histogramme."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``histogram`` et ``table``."""
        # TODO : écrire puis retourner le noyau, de paramètres (histogram, table)
        # Mémoire partagée : shared = gpu.shared.array(LEVELS, np.float32)
        raise NotImplementedError

    def __call__(self, histogram, table) -> None:
        """Remplit ``table``, avec un seul bloc."""
        transform = self.kernel()
        transform[1, LEVELS](histogram, table)  # un seul bloc, un thread par niveau


class TransformWork(StudentWork):
    """Le travail de l'exercice 4, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, histogram, table) -> None:
        """Utilise cette classe pour remplir ``table``."""
        EqualizationTransform()(histogram, table)
