"""Mesure du temps d'exécution (CPU), et statistiques sur plusieurs essais."""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

__all__ = ["Chrono", "Stopwatch", "Timing", "format_duration", "measure", "warm_up"]


class Stopwatch(Protocol):
    """Un chronomètre, pour le CPU (:class:`Chrono`) ou le GPU (``GpuChrono``)."""

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def elapsed_milliseconds(self) -> float: ...


class Chrono:
    """Chronomètre : ``start()``, ``stop()``, puis la durée écoulée."""

    def __init__(self) -> None:
        self._start = 0.0
        self._stop = 0.0

    def start(self) -> None:
        self._start = time.perf_counter()

    def stop(self) -> None:
        self._stop = time.perf_counter()

    def elapsed_seconds(self) -> float:
        return self._stop - self._start

    def elapsed_milliseconds(self) -> float:
        return 1e3 * self.elapsed_seconds()

    def __enter__(self) -> Chrono:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


@dataclass(frozen=True)
class Timing:
    """Durées (en secondes) de plusieurs essais d'un même calcul."""

    samples: tuple[float, ...]

    @property
    def best(self) -> float:
        return min(self.samples)

    @property
    def mean(self) -> float:
        return statistics.fmean(self.samples)

    @property
    def stdev(self) -> float:
        return statistics.stdev(self.samples) if len(self.samples) > 1 else 0.0

    def __str__(self) -> str:
        return (
            f"{format_duration(self.best)} au mieux, moyenne {format_duration(self.mean)} "
            f"± {format_duration(self.stdev)} ({len(self.samples)} essais)"
        )


def measure(function: Callable[[], object], tries: int = 5,
            stopwatch: Stopwatch | None = None, budget: float = math.inf) -> Timing:
    """Exécute ``function`` et retourne les durées.

    Il y a au plus ``tries`` essais, et au moins un : on s'arrête dès que leur
    durée totale atteint ``budget`` secondes.
    """
    stopwatch = stopwatch or Chrono()
    samples: list[float] = []
    while not samples or (len(samples) < tries and sum(samples) < budget):
        stopwatch.start()
        function()
        stopwatch.stop()
        samples.append(1e-3 * stopwatch.elapsed_milliseconds())
    return Timing(tuple(samples))


def warm_up(function: Callable[[], object], seconds: float,
            stopwatch: Stopwatch | None = None) -> None:
    """Lance ``function`` en boucle pendant ``seconds`` secondes, et au moins une fois.

    Le chronomètre attend la fin de chaque lancement : sans lui, on ne ferait
    que remplir la file d'attente du GPU.
    """
    start = time.perf_counter()
    measure(function, 1, stopwatch)
    while time.perf_counter() - start < seconds:
        measure(function, 1, stopwatch)


def format_duration(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} µs"
    if seconds < 1:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.2f} s"
