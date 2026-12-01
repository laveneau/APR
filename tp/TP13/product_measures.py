"""Les mesures du TP, lancées par ``benchmark.py`` avec ``mpiexec``."""

from __future__ import annotations

from exo2 import Exercise2
from exo3 import Exercise3
from exo4 import Exercise4
from exo5 import Exercise5
from exo6 import Exercise6
from exo7 import Exercise7
from grid_patterns import RingBroadcast, RingSum
from opp.mpi_measures import print_measures
from student.exo2 import RotateBlocks
from student.exo3 import TransposeBlocks
from student.exo4 import SimpleProduct
from student.exo5 import CannonProduct
from student.exo6 import FoxProduct
from student.exo7 import SnyderProduct

if __name__ == "__main__":
    rotate, transpose = RotateBlocks(), TransposeBlocks()
    broadcast, total = RingBroadcast(), RingSum()
    print_measures([Exercise2("2 (rotation)", rotate),
                    Exercise3("3 (échange de blocs)", transpose),
                    Exercise4("4 (version simple)", SimpleProduct(broadcast)),
                    Exercise5("5 (Cannon)", CannonProduct(rotate)),
                    Exercise6("6 (Fox)", FoxProduct(broadcast, rotate)),
                    Exercise7("7 (Snyder)", SnyderProduct(transpose, total, rotate))])
