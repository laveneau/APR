"""Base commune des patrons GPU : compilation à la demande et cache des noyaux.

Un patron (MAP, REDUCE, SCAN...) est paramétré par un **foncteur** : une
fonction Python simple (définie avec ``def``, pas de lambda), compilée en
fonction device. Les noyaux d'un patron sont fabriqués par sa méthode statique
``kernel``, dont le cache est commun à tous ses objets : deux objets
``Reduce(addition)`` ne compilent qu'une fois.

Attention : unigpu ne renomme pas les fonctions device ; évitez les noms de la
bibliothèque standard du langage cible (``plus``, ``min``, ``max``...) pour vos
foncteurs, sinon la compilation Metal échoue sur un nom ambigu.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np
import unigpu as gpu

__all__ = [
    "DEFAULT_THREADS",
    "Pattern",
    "as_device",
    "device_function",
    "nb_blocks",
]

#: nombre de threads par bloc par défaut (8 warps)
DEFAULT_THREADS = 256

@cache
def _compiled(functor: Callable[..., Any]) -> Any:
    """Compile ``functor`` une seule fois, grâce au cache."""
    return gpu.jit(device=True)(functor)


def device_function(functor: Callable[..., Any]) -> Any:
    """Le foncteur compilé en fonction device (une seule fois par
    foncteur)."""
    if isinstance(functor, gpu.DeviceFunction):
        return functor
    return _compiled(functor)


def nb_blocks(size: int, threads: int = DEFAULT_THREADS) -> int:
    """Nombre de blocs pour couvrir ``size`` éléments (division arrondie
    au-dessus)."""
    return (size + threads - 1) // threads


def as_device(array: Any) -> gpu.DeviceArray:
    """Le tableau sur le GPU (copié depuis l'hôte si c'est un tableau
    NumPy)."""
    if isinstance(array, gpu.DeviceArray):
        return array
    return gpu.to_device(np.ascontiguousarray(array))


class Pattern:
    """Un patron parallèle, lancé avec ``threads`` threads par bloc.

    Chaque patron fabrique ses noyaux dans une méthode statique
    ``kernel``, avec les paramètres dont il a besoin. Grâce à
    ``functools.cache``, un noyau n'est compilé qu'une fois.
    """

    def __init__(self, threads: int = DEFAULT_THREADS) -> None:
        self.threads = threads
