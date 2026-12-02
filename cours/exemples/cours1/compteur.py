"""La section critique : ``compteur += 1`` n'est pas atomique (cours 1, §2.3).

``self.value += 1`` se compile en trois étapes (*load-modify-store*) : lire la
valeur, lui ajouter 1, écrire le résultat. Deux threads peuvent lire la même
valeur : une des deux incrémentations est perdue. Le module ``dis`` le montre :

    >>> import dis
    >>> [i.opname for i in dis.get_instructions(UnsafeCounter.increment)
    ...  if i.opname.startswith(("LOAD_ATTR", "BINARY_OP", "STORE_ATTR"))]
    ['LOAD_ATTR', 'BINARY_OP', 'STORE_ATTR']

Avec le GIL, la perte est rare (le GIL ne change de thread que toutes les
5 ms) ; sans GIL (Python 3.14t), elle est systématique.

    python -m exemples.cours1.compteur
"""

from __future__ import annotations

import sys
import threading
from abc import ABC, abstractmethod


class Counter(ABC):
    """Un compteur partagé par plusieurs threads."""

    def __init__(self) -> None:
        self.value = 0

    @abstractmethod
    def increment(self) -> None:
        """Ajoute 1 au compteur."""


class UnsafeCounter(Counter):
    """Aucune protection : des incrémentations sont perdues."""

    def increment(self) -> None:
        """Ajoute 1, sans exclusion mutuelle."""
        self.value += 1  # lire, ajouter 1, écrire : trois étapes


class LockedCounter(Counter):
    """La section critique est exécutée en exclusion mutuelle."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()

    def increment(self) -> None:
        """Ajoute 1, avec le verrou."""
        # acquire() ... release(), même en cas d'exception
        with self._lock:
            self.value += 1


def hammer(
    counter: Counter, nb_threads: int = 8, nb_increments: int = 100_000
) -> int:
    """Lance ``nb_threads`` threads qui incrémentent tous le compteur ;
    retourne sa valeur."""

    def work() -> None:
        for _ in range(nb_increments):
            counter.increment()

    threads = [threading.Thread(target=work) for _ in range(nb_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return counter.value


def main() -> None:
    """Compare les deux compteurs."""
    # avec le GIL : changer de thread le plus souvent possible
    sys.setswitchinterval(1e-6)
    expected = 8 * 100_000
    for counter in (UnsafeCounter(), LockedCounter()):
        value = hammer(counter)
        print(
            f"{type(counter).__name__:14} : {value} au lieu de {expected} "
            f"({expected - value} incrémentations perdues)"
        )


if __name__ == "__main__":
    main()
