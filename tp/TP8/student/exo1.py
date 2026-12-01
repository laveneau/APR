"""Exercice 1 : le SCAN naïf, avec un noyau par pas.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import unigpu as gpu

from opp.exercise import StudentWork
from opp.gpu import Pattern, device_function, nb_blocks


class NaiveScan(Pattern):
    """Hillis et Steele sur tout le tableau, en mémoire globale."""

    def __init__(self, functor, threads) -> None:
        super().__init__(threads)
        self.functor = functor

    @staticmethod
    @cache
    def kernel(functor):
        """Le noyau d'un pas, de paramètres ``source``, ``result`` et ``jump``."""
        op = device_function(functor)

        # TODO : écrire puis retourner le noyau d'un pas, de paramètres
        # (source, result, jump), avec un thread par valeur
        raise NotImplementedError

    def __call__(self, source, result) -> None:
        """Lance un noyau par pas ; ``source`` n'est pas modifié."""
        step = self.kernel(self.functor)
        blocks = nb_blocks(source.size, self.threads)
        jumps = [1]
        while 2 * jumps[-1] < source.size:
            jumps.append(2 * jumps[-1])
        # on écrit tour à tour dans result et other, pour finir dans result
        other = gpu.device_array_like(source)
        before, after = source, result if len(jumps) % 2 == 1 else other
        for jump in jumps:
            step[blocks, self.threads](before, after, jump)
            before, after = after, other if after is result else result


class NaiveScanWork(StudentWork):
    """Le travail de l'exercice 1, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, functor, source, result, threads) -> None:
        """Utilise le patron, avec ``threads`` threads par bloc."""
        NaiveScan(functor, threads)(source, result)
