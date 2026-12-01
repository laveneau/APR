"""Vos réductions sont-elles plus rapides que NumPy ? Avec combien de threads ?

    python benchmark.py
    python benchmark.py --width 8192 --height 4096

La durée du GPU est celle du noyau, sans les transferts ni la compilation. Sur
le simulateur (sim), les durées n'ont aucun sens.
"""

from __future__ import annotations

from exo1 import Exercise1
from exo2 import Exercise2
from exo3 import Exercise3
from exo4 import Exercise4
from opp.gpu_benchmark import compare_with_numpy
from student.exo1 import TreeReduceWork
from student.exo2 import ConsecutiveReduceWork
from student.exo3 import WarpReduceWork
from student.exo4 import CommutativeReduceWork

if __name__ == "__main__":
    compare_with_numpy([
        Exercise1("1 (réduction du cours)", TreeReduceWork()),
        Exercise2("2 (valeurs consécutives)", ConsecutiveReduceWork()),
        Exercise3("3 (warps, puis fusion)", WarpReduceWork()),
        Exercise4("4 (opération commutative)", CommutativeReduceWork()),
    ], "--width", "4096", "--height", "2048")
