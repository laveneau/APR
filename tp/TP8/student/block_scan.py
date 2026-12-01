"""La partie commune des deux SCAN par blocs : la méthode offsets_kernel est à
compléter (exercice 2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import cache

import unigpu as gpu

from opp.gpu import Pattern, device_function, nb_blocks


class BlockScan(Pattern, ABC):
    """Le SCAN inclusif en trois étapes du cours.

    Une sous-classe fournit le noyau de la première étape, dont les paramètres
    sont ``source``, ``result`` et ``totals`` (une case par bloc).
    """

    def __init__(self, functor, threads) -> None:
        super().__init__(threads)
        self.functor = functor

    @staticmethod
    @abstractmethod
    def kernel(functor, dtype):
        """Le SCAN de chaque bloc, pour ce foncteur et ce type de valeurs."""

    @staticmethod
    @cache
    def offsets_kernel(functor):
        """Le noyau de la troisième étape, lancé avec un bloc de moins."""
        op = device_function(functor)

        # TODO (exercice 2) : écrire puis retourner le noyau, de paramètres
        # (result, totals)
        raise NotImplementedError

    def __call__(self, source, result) -> None:
        """Calcule dans ``result`` le SCAN de ``source``, par appels récursifs."""
        blocks = nb_blocks(source.size, self.threads)
        totals = gpu.device_array(blocks, source.dtype)
        shared_bytes = self.threads * source.dtype.itemsize
        kernel = self.kernel(self.functor, source.dtype)
        kernel[blocks, self.threads, 0, shared_bytes](source, result, totals)
        if blocks > 1:
            self(totals, totals)  # le même problème, en plus petit
            add_offsets = self.offsets_kernel(self.functor)
            add_offsets[blocks - 1, self.threads](result, totals)
