"""Les durées de vos programmes, avec plusieurs nombres de processus.

    python benchmark.py
    python benchmark.py --processes 1 4 9 16 --size 6144

Ces nombres doivent être des carrés. Ce programme lance ``mpiexec`` lui-même :
ne le lancez pas avec ``mpiexec``.
"""

from __future__ import annotations

import sys

from opp.mpi_benchmark import compare_processes

if __name__ == "__main__":
    sys.exit(compare_processes("product_measures", counts=(1, 4, 9)))
