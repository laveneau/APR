"""Exercice 5 : l'égalisation complète, en enchaînant des patrons.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import unigpu as gpu

from levels import LEVELS
from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks
from provided_steps import HistogramTable, MergeHsv
from student.exo1 import SplitHsv
from student.steps import histogram_step, transform_step


class ApplyTable(Pattern):
    """``new_v[i] = table[v[i]]`` pour tout ``i``."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``table``, ``v`` et ``new_v``."""
        # TODO : écrire puis retourner le noyau, de paramètres (table, v, new_v)
        raise NotImplementedError

    def __call__(self, table, v, new_v) -> None:
        """Remplit ``new_v``, avec un thread par pixel."""
        kernel = self.kernel()
        kernel[nb_blocks(v.size, self.threads), self.threads](table, v, new_v)


class Equalizer:
    """Remplace la valeur V de chaque pixel par T(V).

    ``split(pixels, h, s, v)`` calcule H, S et V, et ``make_table(v, table)``
    calcule la table T.
    """

    def __init__(self, split, make_table) -> None:
        self.split = split
        self.make_table = make_table

    def __call__(self, pixels, result) -> None:
        """Écrit dans ``result`` les pixels de l'image égalisée."""
        h = gpu.device_array(pixels.size, np.float32)
        s = gpu.device_array(pixels.size, np.float32)
        v = gpu.device_array(pixels.size, np.int32)
        table = gpu.device_array(LEVELS, np.float32)
        new_v = gpu.device_array(pixels.size, np.float32)
        # TODO : remplir tous ces tableaux dans le bon ordre, avec self.split,
        # self.make_table, ApplyTable et MergeHsv
        raise NotImplementedError


class EqualizerWork(StudentWork):
    """Le travail de l'exercice 5, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, pixels, result) -> None:
        """Utilise les étapes choisies dans ``steps.py``."""
        make_table = HistogramTable(histogram_step(), transform_step())
        Equalizer(SplitHsv(), make_table)(pixels, result)
