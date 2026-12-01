"""Producteur/consommateur : un tampon FIFO borné (cours 1, §2.8).

Deux implantations de la même interface :class:`Buffer` :

* :class:`SemaphoreBuffer` -- un sémaphore binaire (exclusion mutuelle), un
  sémaphore qui compte les codes disponibles, un qui compte les places libres ;
* :class:`MonitorBuffer` -- un moniteur : un verrou et deux conditions.

L'ordre des P compte : le consommateur attend un code (``P(codes)``) *avant*
de prendre le mutex. Dans l'autre ordre, il dormirait en gardant le mutex, et
le producteur ne pourrait plus rien déposer : interblocage.

    >>> buffer = MonitorBuffer(capacity=2)
    >>> transfer(buffer, list(range(100)), nb_producers=3, nb_consumers=2) == list(range(100))
    True
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections import deque
from typing import Any


class Buffer(ABC):
    """Un tampon borné entre des producteurs et des consommateurs."""

    @abstractmethod
    def produce(self, item: Any) -> None:
        """Dépose ``item`` ; attend s'il n'y a plus de place."""

    @abstractmethod
    def consume(self) -> Any:
        """Retire le plus ancien ; attend si le tampon est vide."""


class SemaphoreBuffer(Buffer):
    """Un mutex, et deux sémaphores qui comptent."""

    def __init__(self, capacity: int) -> None:
        # accès exclusif au tampon
        self._mutex = threading.Semaphore(1)
        self._items = threading.Semaphore(0)  # codes disponibles
        self._free = threading.Semaphore(capacity)  # places libres
        self._fifo: deque[Any] = deque()

    def produce(self, item: Any) -> None:
        """Attend une place, puis dépose ``item``."""
        self._free.acquire()  # P(libres)
        with self._mutex:  # P(mutex) ... V(mutex)
            self._fifo.append(item)
        self._items.release()  # V(codes)

    def consume(self) -> Any:
        """Attend un code, puis retire le plus ancien."""
        self._items.acquire()  # P(codes) d'abord !
        with self._mutex:
            item = self._fifo.popleft()
        self._free.release()  # V(libres)
        return item


class MonitorBuffer(Buffer):
    """Un verrou, et une condition pour chaque attente."""

    def __init__(self, capacity: int) -> None:
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._not_full = threading.Condition(self._lock)
        self._fifo: deque[Any] = deque()
        self._capacity = capacity

    def produce(self, item: Any) -> None:
        """Attend une place, puis dépose ``item``."""
        with self._lock:
            self._not_full.wait_for(
                lambda: len(self._fifo) < self._capacity
            )
            self._fifo.append(item)
            self._not_empty.notify()

    def consume(self) -> Any:
        """Attend un code, puis retire le plus ancien."""
        with self._lock:
            self._not_empty.wait_for(lambda: len(self._fifo) > 0)
            item = self._fifo.popleft()
            self._not_full.notify()
            return item


def transfer(
    buffer: Buffer,
    items: list[Any],
    nb_producers: int = 1,
    nb_consumers: int = 1,
) -> list[Any]:
    """Fait passer ``items`` par le tampon ; retourne ce qui a été
    consommé, trié."""
    received: list[Any] = []
    received_lock = threading.Lock()
    chunks = [items[k::nb_producers] for k in range(nb_producers)]
    counts = [
        len(items) // nb_consumers + (k < len(items) % nb_consumers)
        for k in range(nb_consumers)
    ]

    def producer(chunk: list[Any]) -> None:
        for item in chunk:
            buffer.produce(item)

    def consumer(count: int) -> None:
        for _ in range(count):
            item = buffer.consume()
            with received_lock:
                received.append(item)

    threads = [
        threading.Thread(target=producer, args=(c,)) for c in chunks
    ]
    threads += [
        threading.Thread(target=consumer, args=(c,)) for c in counts
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return sorted(received)


if __name__ == "__main__":
    for buffer in (SemaphoreBuffer(4), MonitorBuffer(4)):
        ok = transfer(buffer, list(range(10_000)), 4, 3) == list(
            range(10_000)
        )
        print(
            f"{type(buffer).__name__:16} : {'correct' if ok else 'FAUX'}"
        )
