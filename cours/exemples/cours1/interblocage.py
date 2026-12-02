"""Interblocage : deux threads, deux verrous, pris dans un ordre différent (cours 1, §2.4).

Le thread 1 prend A puis B ; le thread 2 prend B puis A. Si chacun a pris son
premier verrou, chacun attend l'autre pour toujours : les quatre conditions
(exclusion mutuelle, détention et attente, non-préemption, attente circulaire)
sont réunies. Ici, l'attente est bornée (``timeout``) pour que le programme se
termine et **détecte** l'interblocage.

La solution classique casse l'attente circulaire : tous les threads prennent
les verrous **dans le même ordre** (par exemple, par adresse croissante).

    python -m exemples.cours1.interblocage
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence


class Worker:
    """Un thread qui prend des verrous l'un après l'autre, puis
    travaille."""

    def __init__(
        self,
        name: str,
        locks: Sequence[threading.Lock],
        timeout: float = 0.5,
    ) -> None:
        self.name, self.locks, self.timeout = name, list(locks), timeout
        self.deadlocked = False
        self.thread = threading.Thread(target=self.run)

    def run(self) -> None:
        """Prend puis rend les verrous ; abandonne après un délai."""
        taken: list[threading.Lock] = []
        try:
            for lock in self.locks:
                if not lock.acquire(timeout=self.timeout):
                    # sans timeout : bloqué pour toujours
                    self.deadlocked = True
                    return
                taken.append(lock)
                # laisse le temps à l'autre thread de prendre son verrou
                time.sleep(0.05)
        finally:
            for lock in reversed(taken):
                lock.release()


def run(workers: Sequence[Worker]) -> bool:
    """Lance les threads ; retourne vrai s'il y a eu interblocage."""
    for worker in workers:
        worker.thread.start()
    for worker in workers:
        worker.thread.join()
    return any(worker.deadlocked for worker in workers)


def crossed_order() -> bool:
    """Chaque thread prend d'abord un verrou différent."""
    a, b = threading.Lock(), threading.Lock()
    return run([Worker("1", [a, b]), Worker("2", [b, a])])


def same_order() -> bool:
    """Les deux threads prennent les verrous dans le même ordre."""
    a, b = threading.Lock(), threading.Lock()
    ordered = sorted([a, b], key=id)  # un ordre total sur les verrous
    return run([Worker("1", ordered), Worker("2", ordered)])


def main() -> None:
    """Essaie les deux ordres."""
    print(f"ordre croisé : interblocage = {crossed_order()}")
    print(f"même ordre   : interblocage = {same_order()}")


if __name__ == "__main__":
    main()
