"""Vérification des programmes multithreads (TP 1).

Un programme mal synchronisé donne souvent un résultat juste, par chance. Ces
outils rendent les erreurs visibles presque à chaque exécution.
"""

from __future__ import annotations

import threading
import time

__all__ = ["SlowNumber", "ThreadRecorder"]


class SlowNumber:
    """Un nombre dont l'addition est lente.

    ``total += SlowNumber(x)`` lit ``total``, attend, puis écrit le résultat.
    Sans section critique, les autres threads lisent la même ancienne valeur
    pendant l'attente : des additions sont perdues.
    """

    def __init__(self, value: float, delay: float = 2e-3) -> None:
        self.value, self.delay = value, delay

    def __add__(self, other: float | SlowNumber) -> float:
        time.sleep(self.delay)
        return self.value + float(other)

    __radd__ = __add__

    def __float__(self) -> float:
        return self.value


class ThreadRecorder:
    """Note les threads qui appellent :meth:`visit`, et s'ils y sont tous en même temps."""

    def __init__(self, nb_threads: int, timeout: float = 2.0) -> None:
        self._barrier = threading.Barrier(nb_threads)
        self._timeout = timeout
        self._lock = threading.Lock()
        self.threads: list[threading.Thread] = []
        self.simultaneous = True

    def visit(self) -> None:
        with self._lock:
            self.threads.append(threading.current_thread())
        try:
            self._barrier.wait(self._timeout)
        except threading.BrokenBarrierError:
            self.simultaneous = False

    def uses_main_thread(self) -> bool:
        return any(thread is threading.main_thread() for thread in self.threads)

    def all_finished(self) -> bool:
        return not any(thread.is_alive() for thread in self.threads)
