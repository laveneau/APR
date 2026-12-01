"""Le coût de vos algorithmes PRAM : nombre de pas, travail et PE.

    python benchmark.py
    python benchmark.py --sizes 8 64 512
"""

from __future__ import annotations

import argparse

import exo1
import exo2
import exo3
from opp.pram.benchmark import CostBenchmark
from opp.pram.work import student_folder


def main() -> int:
    """Compare les coûts pour plusieurs tailles ; retourne 0 si tout est juste."""
    parser = argparse.ArgumentParser(description="Benchmark du TP 4")
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 128, 512])
    options = parser.parse_args()
    benchmark = CostBenchmark(options.sizes)
    folder = student_folder()
    works = [
        benchmark.compare("Racines d'une forêt", exo1.exercise(folder).variants),
        benchmark.compare("Supprimer les doublons", exo2.exercise(folder).variants),
        benchmark.compare("Polynôme", exo3.exercise(folder).variants),
    ]
    return 0 if all(works) else 1


if __name__ == "__main__":
    raise SystemExit(main())
