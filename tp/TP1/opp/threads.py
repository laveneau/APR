"""Outils de programmation concurrente du cours 1 : barrière, sémaphore et pool de threads.

Ces classes sont écrites avec les seules primitives du cours (verrou et variable
condition) pour être étudiées. En pratique, le module ``threading`` de Python
propose ``threading.Barrier`` et ``threading.Semaphore``, et ``concurrent.futures``
propose ``ThreadPoolExecutor``.

**Le GIL.** Avec un interpréteur CPython classique, un seul thread exécute du
bytecode Python à la fois : des threads n'accélèrent donc pas un calcul écrit en
Python pur. Depuis Python 3.14, l'interpréteur *free-threaded* (« 3.14t »), sans
GIL, est officiellement pris en charge : les threads s'exécutent alors vraiment
en parallèle. Voir :func:`gil_enabled` et :func:`warn_if_gil`.
"""

from __future__ import annotations

import os
import sys
import threading
import warnings
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any, TypeVar

__all__ = [
    "Barrier",
    "Semaphore",
    "ThreadPool",
    "gil_enabled",
    "warn_if_gil",
]

R = TypeVar("R")


def gil_enabled() -> bool:
    """Indique si le GIL est actif (toujours vrai avant Python 3.13)."""
    is_enabled = getattr(sys, "_is_gil_enabled", None)
    return True if is_enabled is None else bool(is_enabled())


def warn_if_gil() -> None:
    """Prévient que les threads ne vont pas accélérer un calcul en Python
    pur."""
    if gil_enabled():
        warnings.warn(
            "Le GIL est actif : les threads n'accéléreront pas le code Python pur. "
            "Utilisez Python 3.14t (sans GIL) : « uv python install 3.14t ».",
            RuntimeWarning,
            stacklevel=2,
        )


class Barrier:
    """Barrière réutilisable pour ``nb_threads`` threads.

    Un thread qui appelle :meth:`arrive_and_wait` s'endort jusqu'à ce que
    ``nb_threads`` threads soient arrivés ; ils sont alors tous
    réveillés. Le compteur de générations rend la barrière réutilisable :
    un thread rapide qui revient avant le réveil des autres ne peut pas
    les bloquer.
    """

    def __init__(self, nb_threads: int) -> None:
        if nb_threads < 1:
            raise ValueError("une barrière attend au moins un thread")
        self._condition = threading.Condition(threading.Lock())
        self._nb_threads = nb_threads
        self._nb_expected = nb_threads
        self._generation = 0  # nombre d'ouvertures de la barrière

    def arrive_and_wait(self) -> None:
        """Attend que tous les threads soient arrivés à la barrière."""
        with self._condition:
            generation = self._generation
            self._nb_expected -= 1
            if self._nb_expected > 0:
                self._condition.wait_for(
                    lambda: generation != self._generation
                )
            else:
                self._nb_expected = self._nb_threads
                self._generation += 1
                self._condition.notify_all()


class Semaphore:
    """Sémaphore à compteur, dont les opérations P et V prennent un
    nombre d'unités."""

    def __init__(self, initial: int = 0) -> None:
        if initial < 0:
            raise ValueError(
                "la valeur initiale d'un sémaphore est positive"
            )
        self._condition = threading.Condition(threading.Lock())
        self._value = initial

    def acquire(self, units: int = 1) -> None:
        """Opération P : attend que ``units`` unités soient disponibles
        et les prend."""
        units = max(1, units)
        with self._condition:
            self._condition.wait_for(lambda: self._value >= units)
            self._value -= units

    def release(self, units: int = 1) -> None:
        """Opération V : rend ``units`` unités."""
        with self._condition:
            self._value += max(1, units)
            # notify_all : un thread qui attend plusieurs unités ne doit
            # pas « voler » le réveil d'un thread qui n'en attend qu'une
            self._condition.notify_all()

    def __enter__(self) -> Semaphore:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class _JobQueue:
    """File de tâches bloquante, partagée par les threads du pool (un
    moniteur)."""

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.Lock())
        self._jobs: deque[tuple[Future[Any], Callable[[], Any]]] = (
            deque()
        )
        self._closed = False

    def push(self, job: tuple[Future[Any], Callable[[], Any]]) -> None:
        """Ajoute un travail et réveille un thread du pool."""
        with self._condition:
            if self._closed:
                raise RuntimeError("le pool de threads est arrêté")
            self._jobs.append(job)
            self._condition.notify()

    def pop(self) -> tuple[Future[Any], Callable[[], Any]] | None:
        """Retourne une tâche, ou ``None`` quand le pool s'arrête
        (bloquant)."""
        with self._condition:
            self._condition.wait_for(lambda: self._closed or self._jobs)
            return self._jobs.popleft() if self._jobs else None

    def close(self) -> None:
        """Refuse les nouveaux travaux et réveille tous les threads."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class ThreadPool:
    """Pool (« piscine ») de threads exécutant des tâches ``f() -> R``.

    >>> with ThreadPool(2) as pool:
    ...     future = pool.push_task(lambda: 6 * 7)
    ...     future.result()
    42
    """

    max_threads = os.cpu_count() or 1

    def __init__(self, nb_threads: int = max_threads) -> None:
        self._jobs = _JobQueue()
        self._workers: list[threading.Thread] = []
        for _ in range(max(1, min(nb_threads, ThreadPool.max_threads))):
            worker = threading.Thread(
                target=self._worker_loop, daemon=True
            )
            worker.start()
            self._workers.append(worker)

    def push_task(self, task: Callable[[], R]) -> Future[R]:
        """Ajoute une tâche ; le résultat sera disponible dans le futur
        retourné."""
        future: Future[R] = Future()
        self._jobs.push((future, task))
        return future

    def get_real_thread_number(self) -> int:
        """Nombre réel de threads (borné par le nombre de processeurs
        logiques)."""
        return len(self._workers)

    def shutdown(self) -> None:
        """Termine les tâches en attente puis arrête les threads."""
        self._jobs.close()
        for worker in self._workers:
            worker.join()

    def _worker_loop(self) -> None:
        """Chaque thread exécute des travaux jusqu'à l'arrêt."""
        while (job := self._jobs.pop()) is not None:
            future, task = job
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(task())
            except BaseException as error:
                # transmise à l'appelant par le futur
                future.set_exception(error)

    def __enter__(self) -> ThreadPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown()
