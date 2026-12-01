"""Exercice 8 : (bonus) la méthode WHE.

À compléter, puis remplacez ``False`` par ``True`` dans ``is_implemented``.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import unigpu as gpu

from levels import LEVELS
from opp.exercise import StudentWork
from opp.gpu import Pattern, nb_blocks
from student.exo1 import SplitHsv
from student.exo5 import Equalizer
from student.steps import histogram_step, transform_step


class WeightedTable(Pattern):
    """Remplit la table à partir d'un histogramme modifié selon la variance locale.

    ``width`` est la largeur de l'image, et ``strength`` est λ.
    """

    def __init__(self, histogram, transform, width, strength) -> None:
        super().__init__()
        self.histogram = histogram
        self.transform = transform
        self.width = width
        self.strength = strength

    @staticmethod
    @cache
    def squares_kernel():
        """Le noyau qui calcule, pour chaque niveau, la somme des carrés."""
        # TODO : écrire puis retourner le noyau qui calcule, pour chaque niveau, la somme
        # des carrés des différences, de paramètres (value, squares, width)
        raise NotImplementedError

    @staticmethod
    @cache
    def modify_kernel():
        """Le noyau qui calcule l'histogramme modifié."""
        # TODO : écrire puis retourner le noyau qui calcule l'histogramme modifié, de
        # paramètres (counts, squares, modified, size, strength)
        raise NotImplementedError

    def __call__(self, value, table) -> None:
        """Remplit ``table`` à partir des valeurs V de l'image."""
        # TODO : calculer counts, squares, modified (type np.float32), puis la table.
        # Passez np.float32(self.strength) au noyau, et non un réel de Python.
        raise NotImplementedError


class WeightedEqualizerWork(StudentWork):
    """Le travail de l'exercice 8, que le lanceur vérifie."""

    def is_implemented(self) -> bool:
        """``True`` une fois l'exercice écrit."""
        return False

    def __call__(self, pixels, result, width, strength) -> None:
        """Utilise votre ``Equalizer``, avec cette valeur de λ."""
        make_table = WeightedTable(histogram_step(), transform_step(), width, strength)
        Equalizer(SplitHsv(), make_table)(pixels, result)
