"""Vos patrons sont-ils plus rapides que NumPy ?

    python benchmark.py
    python benchmark.py --device metal --width 8192 --height 8192

La durée du GPU est celle du noyau, sans les transferts ni la compilation. Sur
le simulateur (sim), les durées n'ont aucun sens.
"""

from __future__ import annotations

from exo1 import Exercise1
from exo2 import Exercise2
from exo3 import Exercise3
from exo4 import Exercise4
from opp.gpu_benchmark import compare_with_numpy
from student.exo1 import UnaryMapWork
from student.exo2 import BinaryMapWork
from student.exo3 import GatherWork
from student.exo4 import ScatterWork

if __name__ == "__main__":
    compare_with_numpy([
        Exercise1("1 (MAP unaire)", UnaryMapWork()),
        Exercise2("2 (MAP binaire)", BinaryMapWork()),
        Exercise3("3 (GATHER)", GatherWork()),
        Exercise4("4 (SCATTER)", ScatterWork()),
    ], "--width", "4096", "--height", "4096")
