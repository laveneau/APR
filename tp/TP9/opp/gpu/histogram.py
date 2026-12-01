"""Calcul d'histogramme sur GPU (cours 4) : opérations atomiques.

Deux versions :

* :class:`AtomicHistogram` -- chaque thread incrémente directement la case de
  l'histogramme en mémoire globale (``atomic.add``) : simple, mais tous les
  threads se disputent les mêmes cases ;
* :class:`Histogram` -- chaque bloc construit un histogramme privé en mémoire
  partagée (atomiques bien plus rapides, et moins de conflits), puis l'ajoute à
  l'histogramme global.

Le foncteur ``to_bin(value)`` donne la case d'une valeur, entre 0 et
``nb_bins - 1``.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np
import unigpu as gpu

from opp.gpu.pattern import (
    Pattern,
    as_device,
    device_function,
    nb_blocks,
)

__all__ = ["AtomicHistogram", "Histogram"]


class AtomicHistogram(Pattern):
    """Histogramme par opérations atomiques en mémoire globale."""

    def __init__(
        self,
        to_bin: Callable[[Any], int],
        nb_bins: int,
        threads: int = 256,
    ) -> None:
        super().__init__(threads)
        self.to_bin = to_bin
        self.nb_bins = nb_bins

    @staticmethod
    @cache
    def kernel(to_bin: Callable[[Any], int]) -> Any:
        """Le noyau : une addition atomique par valeur."""
        bin_of = device_function(to_bin)

        @gpu.jit
        def histogram_global(values, histogram):
            i = gpu.grid(1)
            if i < values.size:
                gpu.atomic.add(histogram, bin_of(values[i]), 1)

        return histogram_global

    def __call__(self, values: Any, stream: Any = 0) -> Any:
        """Calcule l'histogramme de ``values``, sur le GPU."""
        values = as_device(values).ravel()
        histogram = gpu.to_device(np.zeros(self.nb_bins, np.uint32))
        self.kernel(self.to_bin)[
            nb_blocks(values.size, self.threads), self.threads, stream
        ](values, histogram)
        return histogram


class Histogram(Pattern):
    """Histogramme par blocs : un histogramme partagé par bloc, puis un
    ajout global.

    Chaque bloc traite une tranche contiguë des valeurs. Trop peu de
    blocs, et une partie du GPU ne travaille pas ; trop de blocs, et
    leurs ajouts à l'histogramme global (``nb_bins`` par bloc) coûtent
    cher.

    :param nb_blocks: nombre de blocs ; par défaut, il est choisi d'après
        la taille des données (voir :meth:`block_count`).
    """

    #: par défaut, un bloc compte au moins ce nombre de valeurs par case
    VALUES_PER_BIN = 16
    #: nombre maximal de blocs par défaut : assez pour occuper un gros
    # GPU
    MAX_BLOCKS = 4096

    def __init__(
        self,
        to_bin: Callable[[Any], int],
        nb_bins: int,
        threads: int = 256,
        nb_blocks: int | None = None,
    ) -> None:
        super().__init__(threads)
        self.to_bin = to_bin
        self.nb_bins = nb_bins
        self.nb_blocks = nb_blocks

    def block_count(self, size: int) -> int:
        """Nombre de blocs pour ``size`` valeurs."""
        wanted = self.nb_blocks
        if wanted is None:
            wanted = min(
                size // (self.VALUES_PER_BIN * self.nb_bins),
                self.MAX_BLOCKS,
            )
        return max(1, min(wanted, nb_blocks(size, self.threads)))

    @staticmethod
    @cache
    def kernel(to_bin: Callable[[Any], int]) -> Any:
        """Le noyau : chaque bloc remplit d'abord son histogramme."""
        bin_of = device_function(to_bin)

        @gpu.jit
        def histogram_per_block(values, histogram):
            shared = gpu.shared.array(0, np.uint32)
            nb_bins = histogram.size
            tid = gpu.threadIdx.x
            b = tid
            while b < nb_bins:  # mise à zéro de l'histogramme du bloc
                shared[b] = 0
                b += gpu.blockDim.x
            gpu.syncthreads()
            chunk = (values.size + gpu.gridDim.x - 1) // gpu.gridDim.x
            start = chunk * gpu.blockIdx.x
            stop = min(start + chunk, values.size)
            i = start + tid
            # accès coalescents : les threads lisent des cases voisines
            while i < stop:
                gpu.atomic.add(shared, bin_of(values[i]), 1)
                i += gpu.blockDim.x
            gpu.syncthreads()
            b = tid
            while b < nb_bins:  # ajout à l'histogramme global
                gpu.atomic.add(histogram, b, shared[b])
                b += gpu.blockDim.x

        return histogram_per_block

    def __call__(self, values: Any, stream: Any = 0) -> Any:
        """Calcule l'histogramme de ``values``, sur le GPU."""
        values = as_device(values).ravel()
        histogram = gpu.to_device(np.zeros(self.nb_bins, np.uint32))
        self.kernel(self.to_bin)[
            self.block_count(values.size),
            self.threads,
            stream,
            4 * self.nb_bins,
        ](values, histogram)
        return histogram
