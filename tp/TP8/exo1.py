"""Exercice 1 : un SCAN naïf, avec un noyau par pas.

    python exo1.py --device sim
    python exo1.py --size 16777216 --threads 1024 256 64
"""

from __future__ import annotations

from opp.exercise import run_as_script
from gpu_scan_exercise import ScanExercise


class Exercise1(ScanExercise):
    """Hillis et Steele sur tout le tableau."""


if __name__ == "__main__":
    from student.exo1 import NaiveScanWork

    run_as_script(Exercise1("1 (SCAN naïf)", NaiveScanWork()))
