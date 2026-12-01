"""Les durées de vos programmes, avec plusieurs nombres de processus.

    python benchmark.py
    python benchmark.py --processes 1 2 4 8 --size 100000000

Ce programme lance ``mpiexec`` lui-même : ne le lancez pas avec ``mpiexec``.
"""

from __future__ import annotations

import sys

from opp.mpi_benchmark import compare_processes

if __name__ == "__main__":
    sys.exit(compare_processes("ring_measures"))
