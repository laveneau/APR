"""Exercice 5 : (bonus) un SCAN par warp, puis la fusion des warps.

    python exo5.py --device sim
    python exo5.py --size 16777216 --threads 1024 256 64
"""

from __future__ import annotations

from opp.exercise import run_as_script
from gpu_scan_exercise import ScanExercise


class Exercise5(ScanExercise):
    """Le SCAN par blocs, avec un SCAN par warp dans chaque bloc."""


if __name__ == "__main__":
    from student.exo5 import WarpScanWork

    run_as_script(Exercise5("5 (SCAN par warp)", WarpScanWork()))
