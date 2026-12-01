"""Exercice 7 : (bonus) la méthode AHE.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import unigpu as gpu

from levels import LEVELS
from opp.exercise import StudentWork
from provided_steps import HistogramTable
from student.exo1 import SplitHsv
from student.exo5 import Equalizer
from student.steps import histogram_step, transform_step


class BlendedTransform:
    """Mélange la table que calcule ``transform`` et celle d'un histogramme uniforme.

    ``strength`` est λ : avec 0, la table ne change pas.
    """

    def __init__(self, transform, strength) -> None:
        self.transform = transform
        self.strength = strength

    @staticmethod
    @cache
    def kernel():
        """Le noyau qui modifie la table, de paramètres ``table`` et ``strength``."""
        # TODO : écrire puis retourner le noyau qui modifie la table, de paramètres
        # (table, strength)
        raise NotImplementedError

    def __call__(self, histogram, table) -> None:
        """Remplit ``table`` à partir de l'histogramme."""
        # TODO : remplir la table avec self.transform, puis la modifier avec le noyau.
        # Passez-lui np.float32(self.strength), et non un réel de Python.
        raise NotImplementedError


class BlendedEqualizerWork(StudentWork):
    """Le travail de l'exercice 7, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, pixels, result, strength) -> None:
        """Utilise votre ``Equalizer``, avec cette valeur de λ."""
        transform = BlendedTransform(transform_step(), strength)
        make_table = HistogramTable(histogram_step(), transform)
        Equalizer(SplitHsv(), make_table)(pixels, result)
