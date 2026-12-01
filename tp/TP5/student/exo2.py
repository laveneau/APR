"""Exercice 2 : MAP binaire, ``dst[i] = functor(left[i], right[i])``.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import Pattern, device_function, nb_blocks


class BinaryMap(Pattern):
    """Combine deux tableaux, case par case."""

    @staticmethod
    @cache
    def kernel(functor):
        """Le noyau, pour ce foncteur ; ses paramètres sont ``left``,
        ``right`` et ``dst``."""
        # TODO : écrire puis retourner le noyau
        # (le foncteur se compile avec device_function(functor))
        raise NotImplementedError

    def __call__(self, functor, left, right, dst) -> None:
        """Lance le noyau, avec assez de blocs pour remplir ``dst``."""
        # TODO : lancer self.kernel(functor), avec self.threads threads par bloc
        pass


class BinaryMapWork(StudentWork):
    """Le travail de l'exercice 2, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, functor, left, right, dst) -> None:
        """Utilise le patron, avec 256 threads par bloc."""
        BinaryMap(threads=256)(functor, left, right, dst)
