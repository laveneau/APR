"""Vos SCAN, PARTITION et tris sont-ils plus rapides que NumPy ?

    python benchmark.py
    python benchmark.py --size 134217728 --threads 1024 256 64 32

La durée du GPU ne compte ni les transferts ni la compilation, mais elle compte
l'allocation des tableaux temporaires. Sur le simulateur (sim), les durées
n'ont aucun sens.
"""

from __future__ import annotations

from exo1 import Exercise1
from exo2 import Exercise2
from exo3 import Exercise3
from exo4 import Exercise4
from exo5 import Exercise5
from opp.gpu_benchmark import compare_with_numpy
from student.exo1 import NaiveScanWork
from student.exo2 import CourseScanWork
from student.exo3 import PartitionWork
from student.exo4 import RadixSortWork
from student.exo5 import WarpScanWork

if __name__ == "__main__":
    compare_with_numpy([
        Exercise1("1 (SCAN naïf)", NaiveScanWork()),
        Exercise2("2 (SCAN du cours)", CourseScanWork()),
        Exercise5("5 (SCAN par warp)", WarpScanWork()),
        Exercise3("3 (PARTITION)", PartitionWork()),
        Exercise4("4 (tri par base)", RadixSortWork()),
    ], "--size", str(1 << 24))
