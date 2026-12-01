"""Exercice 1 : de RGB à HSV, avec trois tableaux résultats.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from hsv import hue, saturation
from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks


class SplitHsv(Pattern):
    """Range H, S et V dans trois tableaux."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``pixels``, ``h``, ``s`` et ``v``."""
        # TODO : écrire puis retourner le noyau, de paramètres (pixels, h, s, v)
        raise NotImplementedError

    def __call__(self, pixels, h, s, v) -> None:
        """Remplit ``h``, ``s`` et ``v``, avec un thread par pixel."""
        # TODO : lancer le noyau, avec nb_blocks(pixels.size, self.threads) blocs
        raise NotImplementedError


class SplitWork(StudentWork):
    """Le travail de l'exercice 1, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, pixels, h, s, v) -> None:
        """Utilise le patron, avec 256 threads par bloc."""
        SplitHsv()(pixels, h, s, v)
