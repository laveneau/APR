"""Exercice 3 : GATHER, ``dst[i] = src[index[i]]``.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks


class Gather(Pattern):
    """Remplit chaque case de ``dst`` avec une valeur choisie dans ``src``."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``src``, ``index`` et ``dst``."""
        # TODO : écrire puis retourner le noyau (chaque thread va chercher une valeur)
        raise NotImplementedError

    def __call__(self, src, index, dst) -> None:
        """Lance le noyau, avec assez de blocs pour tous les threads."""
        # TODO : lancer self.kernel(), avec self.threads threads par bloc
        pass


class GatherWork(StudentWork):
    """Le travail de l'exercice 3, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, src, index, dst) -> None:
        """Utilise le patron, avec 256 threads par bloc."""
        Gather(threads=256)(src, index, dst)
