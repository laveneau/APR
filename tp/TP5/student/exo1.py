"""Exercice 1 : MAP unaire, ``dst[i] = functor(src[i])``.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import Pattern, device_function, nb_blocks


class UnaryMap(Pattern):
    """Applique une fonction à chaque valeur d'un tableau."""

    @staticmethod
    @cache
    def kernel(functor):
        """Le noyau, pour ce foncteur ; ses paramètres sont ``src`` et ``dst``."""
        # TODO : écrire puis retourner le noyau
        # (le foncteur se compile avec device_function(functor))
        raise NotImplementedError

    def __call__(self, functor, src, dst) -> None:
        """Lance le noyau, avec assez de blocs pour remplir ``dst``."""
        # TODO : lancer self.kernel(functor), avec self.threads threads par bloc
        pass


class UnaryMapWork(StudentWork):
    """Le travail de l'exercice 1, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, functor, src, dst) -> None:
        """Utilise le patron, avec 256 threads par bloc."""
        UnaryMap(threads=256)(functor, src, dst)
