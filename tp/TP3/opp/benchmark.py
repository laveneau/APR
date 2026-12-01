"""Comparaison des durées de plusieurs programmes qui font le même calcul.

Chaque programme est un :class:`Candidate`. Le premier sert de référence : les
autres sont comparés à lui. Chaque programme est lancé au moins une fois
avant les mesures : la compilation des noyaux et la création des threads ne
comptent pas. Un programme GPU est lancé plus longtemps (``warmup``), pour que le
GPU soit chaud.

Chaque programme a son chronomètre : ``Chrono`` pour le CPU, ``GpuChrono`` pour le
GPU. On peut donc comparer un calcul NumPy et un noyau, sans les transferts.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from opp.chrono import Chrono, Stopwatch, Timing, format_duration, measure, warm_up

__all__ = ["Benchmark", "Candidate"]


@dataclass(frozen=True)
class Candidate:
    """Un programme à mesurer ; ``run`` ne doit contenir que le calcul."""

    name: str
    run: Callable[[], object]
    stopwatch: Stopwatch = field(default_factory=Chrono)
    warmup: float = 0.0  # durée minimale des lancements non mesurés, en secondes


class Benchmark:
    """Mesure des programmes, et affiche leur durée et leur accélération."""

    def __init__(self, tries: int = 10, budget: float = 2.0,
                 output: Callable[[str], None] = print) -> None:
        self._tries = tries
        self._budget = budget
        self._output = output

    def compare(self, title: str, candidates: Sequence[Candidate]) -> list[Timing]:
        """Les durées de chaque programme ; le premier est la référence."""
        self._output(title)
        timings: list[Timing] = []
        for candidate in candidates:
            warm_up(candidate.run, candidate.warmup, candidate.stopwatch)
            timings.append(measure(candidate.run, self._tries,
                                   candidate.stopwatch, self._budget))
            speedup = timings[0].best / timings[-1].best
            self._output(f"  {candidate.name:<40} {format_duration(timings[-1].best):>10}"
                         f"   x {speedup:.2f}")
        return timings
