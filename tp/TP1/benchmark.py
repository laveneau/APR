"""Vos programmes sont-ils plus rapides avec plusieurs threads ?

    python benchmark.py
    python benchmark.py --terms 10000000 --end 200000

La référence est votre programme avec un seul thread. Avec le GIL, les threads
n'accélèrent pas ces calculs : comparez avec Python 3.14t.
"""

from __future__ import annotations

import argparse
import os
from functools import partial

from opp.benchmark import Benchmark, Candidate
from opp.threads import gil_enabled
from pi_exercise import PiWork, partial_sum
from student.exo2 import PiWithCells
from student.exo3 import PiWithLock
from student.exo4 import PiWithMonitor
from student.exo5 import TwinPrimes


def thread_counts() -> list[int]:
    """1, 2, 4... jusqu'au nombre de processeurs logiques."""
    maximum, counts = os.cpu_count() or 1, [1]
    while 2 * counts[-1] <= maximum:
        counts.append(2 * counts[-1])
    return counts


def main() -> None:
    """Mesure chaque exercice écrit, pour plusieurs nombres de threads."""
    parser = argparse.ArgumentParser(description="Benchmark du TP 1")
    parser.add_argument("--terms", type=int, default=1 << 21, help="termes du calcul de pi")
    parser.add_argument("--end", type=int, default=50_000, help="fin de l'intervalle (exercice 5)")
    parser.add_argument("--tries", type=int, default=5, help="nombre maximal de mesures")
    options = parser.parse_args()

    print(f"GIL actif : {gil_enabled()}")
    benchmark = Benchmark(options.tries)
    works: list[tuple[str, PiWork]] = [
        ("exercice 2, pi avec des cases", PiWithCells()),
        ("exercice 3, pi avec un verrou", PiWithLock()),
        ("exercice 4, pi avec un moniteur", PiWithMonitor()),
    ]
    for title, work in works:
        if work.is_implemented():
            benchmark.compare(title, [
                Candidate(f"{p} thread(s)", partial(work, p, options.terms, partial_sum))
                for p in thread_counts()])
        else:
            print(f"{title} : à écrire")
    twins = TwinPrimes()
    if twins.is_implemented():
        benchmark.compare("exercice 5, nombres premiers jumeaux", [
            Candidate(f"{p} thread(s)", partial(twins, 1, options.end, p))
            for p in thread_counts()])
    else:
        print("exercice 5, nombres premiers jumeaux : à écrire")


if __name__ == "__main__":
    main()
