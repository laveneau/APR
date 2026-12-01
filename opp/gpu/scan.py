"""Patron SCAN sur GPU (cours 4) : scan par blocs, en trois étapes.

1. chaque bloc fait un scan inclusif de ses valeurs en mémoire partagée (sauts
   doublants de Hillis et Steele) et range son total dans ``sums`` ;
2. on fait un scan inclusif de ``sums`` (récursivement : c'est le même patron) ;
3. chaque élément du bloc ``b > 0`` est combiné avec ``sums[b-1]``, le total de
   tous les blocs qui le précèdent.

Le foncteur doit être associatif (pas forcément commutatif : l'ordre des
opérandes est toujours respecté).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np
import unigpu as gpu

from opp.gpu.pattern import (
    DEFAULT_THREADS,
    Pattern,
    as_device,
    device_function,
    nb_blocks,
)

__all__ = ["ExclusiveScan", "InclusiveScan"]


class InclusiveScan(Pattern):
    """Scan inclusif :
    ``result[i] = data[0] ⊕ data[1] ⊕ ... ⊕ data[i]``."""

    def __init__(
        self,
        functor: Callable[[Any, Any], Any],
        threads: int = DEFAULT_THREADS,
    ) -> None:
        super().__init__(threads)
        self.functor = functor

    @staticmethod
    @cache
    def kernel(functor: Callable[[Any, Any], Any], dtype: np.dtype
    ) -> Any:
        """Les noyaux des étapes 1 (scan des blocs) et 3 (décalages)."""
        op = device_function(functor)

        @gpu.jit
        def scan_per_block(data, result, sums):
            shared = gpu.shared.array(0, dtype)
            tid = gpu.threadIdx.x
            i = gpu.grid(1)
            start = gpu.blockIdx.x * gpu.blockDim.x
            # nombre de valeurs du bloc
            last = min(gpu.blockDim.x, data.size - start)
            if tid < last:
                shared[tid] = data[i]
            gpu.syncthreads()
            jump = 1
            while jump < last:
                if tid < last:
                    value = shared[tid]
                # tout le monde a lu avant que quiconque écrive
                gpu.syncthreads()
                if tid < last and tid + jump < last:
                    shared[tid + jump] = op(value, shared[tid + jump])
                gpu.syncthreads()
                jump *= 2
            if tid < last:
                result[i] = shared[tid]
            if tid == 0:
                sums[gpu.blockIdx.x] = shared[last - 1]

        @gpu.jit
        def add_offsets(result, sums):
            # lancé avec un bloc de moins : le bloc 0 n'a rien à ajouter
            block = gpu.blockIdx.x + 1
            i = block * gpu.blockDim.x + gpu.threadIdx.x
            if i < result.size:
                result[i] = op(sums[block - 1], result[i])

        return scan_per_block, add_offsets

    def __call__(
        self, data: Any, result: Any = None, stream: Any = 0
    ) -> Any:
        """Scan de ``data`` dans ``result`` (créé si besoin, peut être
        ``data``)."""
        data = as_device(data).ravel()
        if result is None:
            result = gpu.device_array(data.size, data.dtype)
        if result.size != data.size:
            raise ValueError(
                "InclusiveScan : data et result n'ont pas la même taille"
            )
        if data.size:
            self._scan(data, result.ravel(), stream)
        return result

    def _scan(self, data: Any, result: Any, stream: Any) -> None:
        """Fait les trois étapes ; la deuxième est récursive."""
        scan_per_block, add_offsets = self.kernel(
            self.functor, data.dtype
        )
        blocks = nb_blocks(data.size, self.threads)
        sums = gpu.device_array(blocks, data.dtype)
        scan_per_block[
            blocks,
            self.threads,
            stream,
            self.threads * data.dtype.itemsize,
        ](data, result, sums)
        if blocks > 1:
            # étape 2 : récursion sur les totaux
            self._scan(sums, sums, stream)
            add_offsets[blocks - 1, self.threads, stream](result, sums)


class ExclusiveScan(Pattern):
    """Scan exclusif : ``result[0] = nil`` et
    ``result[i] = data[0] ⊕ ... ⊕ data[i-1]``.

    Il se ramène au scan inclusif du tableau décalé d'une case vers la
    droite.
    """

    def __init__(
        self,
        functor: Callable[[Any, Any], Any],
        threads: int = DEFAULT_THREADS,
    ) -> None:
        super().__init__(threads)
        self.functor = functor
        self._inclusive = InclusiveScan(functor, threads)

    @staticmethod
    @cache
    def kernel() -> Any:
        """Le noyau qui décale les valeurs d'une case vers la droite."""

        @gpu.jit
        def shift_right(data, shifted, nil):
            i = gpu.grid(1)
            if i < shifted.size:
                shifted[i] = nil if i == 0 else data[i - 1]

        return shift_right

    def __call__(
        self, data: Any, nil: Any, result: Any = None, stream: Any = 0
    ) -> Any:
        """Calcule le scan exclusif de ``data``.

        :param nil: l'élément neutre, première valeur du résultat.
        :param result: s'il n'est pas donné, il est créé.
        """
        data = as_device(data).ravel()
        if result is None:
            result = gpu.device_array(data.size, data.dtype)
        if data.size:
            shifted = gpu.device_array(data.size, data.dtype)
            self.kernel()[
                nb_blocks(data.size, self.threads), self.threads, stream
            ](data, shifted, data.dtype.type(nil))
            self._inclusive(shifted, result, stream)
        return result
