"""Verrou actif (*spinlock*) sur GPU, et chronomètre GPU.

**Attention aux verrous actifs sur GPU.** Les threads d'un même warp (CUDA
avant Volta) ou d'un même groupe SIMD (GPU Apple, et souvent OpenCL) avancent
ensemble. Si deux threads du même groupe se disputent un verrou, celui qui l'a
pris attend que l'autre ait fini de tourner dans sa boucle d'attente, et
l'autre attend que le premier ait rendu le verrou : interblocage. Le simulateur
d'unigpu, qui exécute les threads un par un, ne le détecte pas.

Règle portable : **un seul thread par bloc** prend le verrou (par exemple le
thread 0, après une barrière), puis travaille pour le bloc.

**Visibilité des écritures.** Le verrou assure l'exclusion mutuelle, pas la
visibilité : sans barrière mémoire (``__threadfence()`` en CUDA, que unigpu ne
propose pas), un bloc peut lire dans son cache une valeur périmée de la donnée
protégée. Dans la section critique, lisez et écrivez donc la mémoire globale
avec des opérations atomiques (``gpu.atomic.add(t, i, 0)`` pour lire,
``gpu.atomic.exch`` pour écrire). Sur Metal, ``t[0] = t[0] + 1`` sous verrou
perd 98 % des incrémentations ; la version atomique n'en perd aucune.
"""

from __future__ import annotations

from typing import Any

import unigpu as gpu

__all__ = ["GpuChrono", "lock", "unlock"]


@gpu.jit(device=True)
def lock(mutex, index):
    """Prend le verrou ``mutex[index]`` (0 = libre, 1 = pris) : attente
    active."""
    while gpu.atomic.cas(mutex, index, 0, 1) != 0:
        pass


@gpu.jit(device=True)
def unlock(mutex, index):
    """Rend le verrou ``mutex[index]``."""
    gpu.atomic.exch(mutex, index, 0)


class GpuChrono:
    """Chronomètre GPU : deux événements placés dans un flux (*stream*).

    >>> chrono = GpuChrono()
    >>> chrono.start(); kernel[blocks, threads](...); chrono.stop()  # doctest: +SKIP
    >>> chrono.elapsed_milliseconds()                                 # doctest: +SKIP
    """

    def __init__(self, stream: Any = 0) -> None:
        self._stream = stream
        self._start = gpu.event()
        self._stop = gpu.event()

    def start(self) -> None:
        """Enregistre l'instant du début dans la file du GPU."""
        self._start.record(self._stream)

    def stop(self) -> None:
        """Enregistre l'instant de fin dans la file du GPU."""
        self._stop.record(self._stream)

    def elapsed_milliseconds(self) -> float:
        """Durée entre les deux événements (attend la fin du second)."""
        return float(self._start.elapsed_time(self._stop))

    def __enter__(self) -> GpuChrono:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
