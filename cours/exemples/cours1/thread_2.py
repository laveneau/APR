"""Second exemple : π par la formule de Leibniz, avec p threads (cours 1, §2.1).

    π/4 = 1 - 1/3 + 1/5 - 1/7 + ...

Le thread ``num`` calcule les termes ``num, num + p, num + 2p...`` dans une
variable locale (sa pile), puis range sa somme partielle dans ``results[num]``.

    python -m exemples.cours1.thread_2 8       # avec le GIL : pas plus rapide
    python3.14t -m exemples.cours1.thread_2 8  # sans GIL : environ 5 fois plus rapide
"""

import sys
import threading

from opp.chrono import Chrono
from opp.threads import gil_enabled

LIMIT = 1 << 24


def partial_sum(num: int, nb_threads: int, results: list[float]) -> None:
    """Additionne un terme sur ``nb_threads``, à partir de ``num``."""
    acc = 0.0
    for n in range(num, LIMIT, nb_threads):
        acc += (-1.0) ** n / (2.0 * n + 1.0)
    results[num] = acc


def evaluate(nb_threads: int) -> float:
    """Calcule pi avec ``nb_threads`` threads."""
    results = [0.0] * nb_threads
    threads = [
        threading.Thread(
            target=partial_sum, args=(i, nb_threads, results)
        )
        for i in range(nb_threads)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return 4.0 * sum(results)


def main() -> None:
    """Compare les durées avec un seul thread et avec plusieurs."""
    nb_threads = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    print(f"GIL actif : {gil_enabled()}")
    for p in (1, nb_threads):
        with Chrono() as chrono:
            pi = evaluate(p)
        duration = chrono.elapsed_milliseconds()
        print(f"{p} thread(s) : pi = {pi:.12f} en {duration:.0f} ms")


if __name__ == "__main__":
    main()
