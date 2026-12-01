"""Patrons parallèles sur GPU, écrits avec unigpu (cours 4, TP 5 à 10).

Chaque patron est une classe paramétrée par un foncteur ; ses noyaux sont
compilés à la première utilisation puis gardés en cache.

Un module n'est chargé que si l'on utilise un de ses noms : l'archive d'un TP
peut donc ne pas contenir les patrons que les étudiants doivent écrire.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "elementwise": ("BinaryMap", "Gather", "ParallelFor", "Scatter", "UnaryMap"),
    "histogram": ("AtomicHistogram", "Histogram"),
    "pattern": ("DEFAULT_THREADS", "Pattern", "as_device", "device_function", "nb_blocks"),
    "reduce": ("Reduce",),
    "scan": ("ExclusiveScan", "InclusiveScan"),
    "sync": ("GpuChrono", "lock", "unlock"),
}
_MODULES = {name: module for module, names in _EXPORTS.items() for name in names}

__all__ = sorted(_MODULES)


def __getattr__(name: str) -> Any:
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{_MODULES[name]}"), name)
