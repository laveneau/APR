"""π avec un pool de threads : plus de tâches que de threads (cours 1, §4.3 et §4.5).

Deux façons d'attendre la fin des tâches :

* un sémaphore initialisé à 0 : chaque tâche fait V, le programme fait P(nb_tâches) ;
* des *futurs* : ``push_task`` retourne un futur, dont ``result()`` attend la valeur.

    python -m exemples.cours1.pi_pool       # avec le GIL : aucun gain
    python3.14t -m exemples.cours1.pi_pool  # sans GIL
"""

from __future__ import annotations

import os
from collections.abc import Callable

from opp.chrono import Chrono
from opp.threads import Semaphore, ThreadPool, gil_enabled

LIMIT = 1 << 24


def leibniz(first: int, step: int) -> float:
    """Somme des termes ``first, first + step, ...`` de la série de
    Leibniz."""
    acc = 0.0
    for n in range(first, LIMIT, step):
        acc += (-1.0) ** n / (2.0 * n + 1.0)
    return acc


def with_semaphore(pool: ThreadPool, nb_tasks: int) -> float:
    """Un sémaphore compte les tâches finies."""
    results = [0.0] * nb_tasks
    done = Semaphore(0)

    def task(i: int) -> None:
        results[i] = leibniz(i, nb_tasks)
        done.release()  # V

    for i in range(nb_tasks):
        # i=i : la valeur de i maintenant
        pool.push_task(lambda i=i: task(i))
    done.acquire(nb_tasks)  # P(nb_tasks) : attend toutes les tâches
    return 4.0 * sum(results)


def with_futures(pool: ThreadPool, nb_tasks: int) -> float:
    """Chaque futur attend puis donne un résultat."""
    futures = [
        pool.push_task(lambda i=i: leibniz(i, nb_tasks))
        for i in range(nb_tasks)
    ]
    return 4.0 * sum(future.result() for future in futures)


def main() -> None:
    """Compare le calcul séquentiel et les deux versions parallèles."""
    nb_workers = os.cpu_count() or 1
    print(f"GIL actif : {gil_enabled()}")
    with Chrono() as chrono:
        pi = 4.0 * leibniz(0, 1)
    print(
        f"séquentiel : {pi:.12f} en {chrono.elapsed_milliseconds():.0f} ms"
    )
    evaluations: list[tuple[str, Callable[[ThreadPool, int], float]]] = [
        ("sémaphore", with_semaphore),
        ("futurs", with_futures),
    ]
    with ThreadPool(nb_workers) as pool:
        for name, evaluate in evaluations:
            with Chrono() as chrono:
                pi = evaluate(pool, 4 * nb_workers)
            print(
                f"{name:10} : {pi:.12f} en {chrono.elapsed_milliseconds():.0f} ms "
                f"({nb_workers} threads, {4 * nb_workers} tâches)"
            )


if __name__ == "__main__":
    main()
