"""Exercice 4 : SCATTER, ``dst[index[i]] = src[i]``.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks


class Scatter(Pattern):
    """Range chaque valeur de ``src`` dans une case choisie de ``dst``."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``src``, ``index`` et ``dst``."""
        # TODO : écrire puis retourner le noyau (chaque thread dépose une valeur)
        raise NotImplementedError

    def __call__(self, src, index, dst) -> None:
        """Lance le noyau, avec assez de blocs pour tous les threads."""
        # TODO : lancer self.kernel(), avec self.threads threads par bloc
        pass


class ScatterWork(StudentWork):
    """Le travail de l'exercice 4, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, src, index, dst) -> None:
        """Utilise le patron, avec 256 threads par bloc."""
        Scatter(threads=256)(src, index, dst)
