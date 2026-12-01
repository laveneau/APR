"""Exercice 6 : (bonus) l'égalisation sans calculer H ni S.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import unigpu as gpu

from levels import LEVELS
from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks
from provided_steps import HistogramTable
from student.steps import histogram_step, transform_step


class FastEqualizer(Pattern):
    """Le même résultat que ``Equalizer``, sans les tableaux H et S."""

    def __init__(self, make_table) -> None:
        super().__init__()
        self.make_table = make_table

    @staticmethod
    @cache
    def value_kernel():
        """Le noyau qui calcule V, de paramètres ``pixels`` et ``v``."""
        # TODO : écrire puis retourner le noyau qui calcule V, de paramètres (pixels, v)
        raise NotImplementedError

    @staticmethod
    @cache
    def apply_kernel():
        """Le noyau qui calcule le résultat, à partir de V et de la table."""
        # TODO : écrire puis retourner le noyau qui calcule le résultat, de paramètres
        # (pixels, v, table, result)
        raise NotImplementedError

    def __call__(self, pixels, result) -> None:
        """Écrit dans ``result`` les pixels de l'image égalisée."""
        # TODO : créer les tableaux v et table, puis enchaîner les étapes
        raise NotImplementedError


class FastEqualizerWork(StudentWork):
    """Le travail de l'exercice 6, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, pixels, result) -> None:
        """Utilise les étapes choisies dans ``steps.py``."""
        make_table = HistogramTable(histogram_step(), transform_step())
        FastEqualizer(make_table)(pixels, result)
