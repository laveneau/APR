"""Exercice 2 : le SCAN par blocs du cours.

    python exo2.py --device sim
    python exo2.py --size 16777216 --threads 1024 256 64
"""

from __future__ import annotations

from opp.exercise import run_as_script
from gpu_scan_exercise import ScanExercise


class Exercise2(ScanExercise):
    """Hillis et Steele dans chaque bloc, puis la fusion des blocs."""


if __name__ == "__main__":
    from student.exo2 import CourseScanWork

    run_as_script(Exercise2("2 (SCAN du cours)", CourseScanWork()))
