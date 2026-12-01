"""Lecteurs/rédacteurs : plusieurs lecteurs ensemble, ou un seul rédacteur (cours 1, §2.9).

Le moniteur :class:`ReadWriteLock` ne protège pas la ressource elle-même : il
compte les lecteurs et les rédacteurs, et les lectures se font *hors* du
moniteur, donc en parallèle. Priorité aux rédacteurs : dès qu'un rédacteur
attend, les nouveaux lecteurs attendent aussi (sinon, un flot continu de
lecteurs affamerait les rédacteurs).

    >>> account = Account(100)
    >>> check_invariant(account, nb_readers=6, nb_writers=3)
    True
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager


class ReadWriteLock:
    """Plusieurs lecteurs, ou un seul rédacteur."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._can_read = threading.Condition(self._lock)
        self._can_write = threading.Condition(self._lock)
        self._readers = 0  # lecteurs en train de lire
        self._writing = False  # un rédacteur écrit
        self._waiting_writers = 0  # rédacteurs en attente

    @contextmanager
    def reading(self) -> Iterator[None]:
        """Pour lire : ``with rw.reading():``."""
        with self._lock:  # début de lecture
            self._can_read.wait_for(
                lambda: not self._writing and self._waiting_writers == 0
            )
            self._readers += 1
        try:
            yield  # la lecture, hors du moniteur
        finally:
            with self._lock:  # fin de lecture
                self._readers -= 1
                if self._readers == 0:
                    self._can_write.notify()

    @contextmanager
    def writing(self) -> Iterator[None]:
        """Pour écrire : ``with rw.writing():``."""
        with self._lock:
            self._waiting_writers += 1
            self._can_write.wait_for(
                lambda: not self._writing and self._readers == 0
            )
            self._waiting_writers -= 1
            self._writing = True
        try:
            yield
        finally:
            with self._lock:
                self._writing = False
                self._can_write.notify()
                self._can_read.notify_all()


class Account:
    """Un compte bancaire, dont on vérifie qu'il n'est jamais lu pendant
    une écriture."""

    def __init__(self, balance: int) -> None:
        self.balance = balance
        self.rw = ReadWriteLock()
        self.readers_now = 0
        self.violations = 0
        self._stats = threading.Lock()

    def read(self) -> int:
        """Lit le solde, avec d'autres lecteurs éventuels."""
        with self.rw.reading():
            with self._stats:
                self.readers_now += 1
            value = self.balance
            with self._stats:
                self.readers_now -= 1
            return value

    def deposit(self, amount: int) -> None:
        """Ajoute ``amount`` au solde, seul dans le compte."""
        with self.rw.writing():
            with self._stats:
                if self.readers_now:
                    # un lecteur lit pendant l'écriture : erreur
                    self.violations += 1
            self.balance += amount


def check_invariant(
    account: Account,
    nb_readers: int = 4,
    nb_writers: int = 2,
    rounds: int = 2000,
) -> bool:
    """Vrai si personne ne lit pendant un dépôt, et si aucun dépôt
    n'est perdu."""

    def reader() -> None:
        for _ in range(rounds):
            account.read()

    def writer() -> None:
        for _ in range(rounds):
            account.deposit(1)

    threads = [threading.Thread(target=reader) for _ in range(nb_readers)]
    threads += [threading.Thread(target=writer) for _ in range(nb_writers)]
    start = account.balance
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return (
        account.violations == 0
        and account.balance == start + nb_writers * rounds
    )


if __name__ == "__main__":
    print("invariant respecté :", check_invariant(Account(0)))
