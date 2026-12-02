"""Le GIL, et comment s'en passer (cours 1, §2.2).

Mesure l'accélération de p threads sur trois calculs en Python pur :

* ``local`` : chaque thread n'utilise que ses variables locales ;
* ``shared`` : les threads lisent tous le même objet Python (un réel dans une
  liste partagée) ;
* ``private`` : idem, mais chaque thread lit sa propre copie de l'objet.

Avec le GIL, aucun ne va plus vite. Sans GIL (Python 3.14t), ``local`` et
``private`` vont p fois plus vite, mais pas ``shared`` : chaque lecture d'un
objet modifie son compteur de références, et plusieurs cœurs qui modifient la
même case mémoire se la disputent (opérations atomiques, ligne de cache qui
passe d'un cœur à l'autre).

    python -m exemples.cours1.gil          # Python classique
    python3.14t -m exemples.cours1.gil     # sans GIL
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from opp.chrono import measure
from opp.threads import gil_enabled

WORK = 2_000_000
SHARED = [1.0000001]  # un objet partagé par tous les threads


def local(n: int) -> float:
    """Chaque thread n'utilise que ses variables."""
    acc, x = 0.0, 1.0000001
    for _ in range(n):
        acc += x
    return acc


def shared(n: int) -> float:
    """Chaque tour utilise un objet partagé."""
    acc = 0.0
    for _ in range(n):
        acc += SHARED[0]  # le même objet float pour tous les threads
    return acc


def private(n: int) -> float:
    """L'objet partagé n'est lu qu'une fois."""
    # une copie privée, faite une seule fois
    acc, x = 0.0, SHARED[0] + 0.0
    for _ in range(n):
        acc += x
    return acc


def speedup(task: Callable[[int], float], nb_threads: int) -> float:
    """Temps sur 1 thread / temps sur ``nb_threads`` threads, à travail
    total égal."""

    def run(p: int) -> None:
        with ThreadPoolExecutor(p) as pool:
            list(pool.map(task, [WORK // p] * p))

    one = measure(lambda: run(1), 3).best
    many = measure(lambda: run(nb_threads), 3).best
    return one / many


def main() -> None:
    """Affiche l'accélération de chaque calcul."""
    p = (
        int(sys.argv[1])
        if len(sys.argv) > 1
        else min(8, os.cpu_count() or 1)
    )
    print(
        f"Python {sys.version.split()[0]}, GIL actif : {gil_enabled()}, {p} threads"
    )
    for task in (local, shared, private):
        print(
            f"\t{task.__name__:8} : accélération {speedup(task, p):.1f}"
        )


if __name__ == "__main__":
    main()
