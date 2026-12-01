"""Les étapes fournies.

``MergeHsv`` et ``HistogramTable`` sont utiles dans plusieurs exercices.
``CourseHistogram`` et ``CourseTransform`` utilisent les patrons du cours : les
exercices sur l'égalisation ne dépendent donc pas des exercices 2 à 4.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import unigpu as gpu

from hsv import hsv_to_rgb
from levels import LEVELS
from opp.gpu import Histogram, InclusiveScan, Pattern, nb_blocks


class MergeHsv(Pattern):
    """Calcule les pixels RGB à partir des trois tableaux H, S et V."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau, de paramètres ``hue``, ``saturation``, ``value`` et ``result``."""

        @gpu.jit
        def merge(hue, saturation, value, result):
            i = gpu.grid(1)
            if i < result.size:
                result[i] = hsv_to_rgb(hue[i], saturation[i], value[i])

        return merge

    def __call__(self, hue, saturation, value, result) -> None:
        """Remplit ``result``, avec un thread par pixel."""
        kernel = self.kernel()
        kernel[nb_blocks(result.size, self.threads), self.threads](
            hue, saturation, value, result)


def same_level(value):
    """Le niveau d'une valeur V est cette valeur."""
    return value


def add_counts(left, right):
    """L'opération du SCAN."""
    return left + right


class CourseHistogram:
    """L'histogramme par blocs du cours."""

    def __call__(self, value, histogram) -> None:
        """Range dans ``histogram`` le nombre de pixels de chaque niveau."""
        histogram.copy_to_device(Histogram(same_level, LEVELS)(value))


class CourseTransform(Pattern):
    """La table T(l) : le SCAN du cours, puis une division."""

    @staticmethod
    @cache
    def kernel():
        """Le noyau de la division, de paramètres ``totals`` et ``table``."""

        @gpu.jit
        def scale(totals, table):
            i = gpu.grid(1)
            if i < totals.size:
                table[i] = (np.float32(255) * np.float32(totals[i])
                            / np.float32(totals[totals.size - 1]))

        return scale

    def __call__(self, histogram, table) -> None:
        """Remplit ``table`` à partir de l'histogramme."""
        totals = InclusiveScan(add_counts, self.threads)(histogram)
        kernel = self.kernel()
        kernel[nb_blocks(LEVELS, self.threads), self.threads](totals, table)


class HistogramTable:
    """Remplit la table d'une image : l'histogramme de V, puis la transformation.

    ``histogram(value, counts)`` et ``transform(counts, table)`` remplissent leur
    second tableau.
    """

    def __init__(self, histogram, transform) -> None:
        self.histogram = histogram
        self.transform = transform

    def __call__(self, value, table) -> None:
        """Remplit ``table`` à partir des valeurs V de l'image."""
        counts = gpu.device_array(LEVELS, np.uint32)
        self.histogram(value, counts)
        self.transform(counts, table)
