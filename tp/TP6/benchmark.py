"""Vos filtres sont-ils plus rapides que NumPy ?

    python benchmark.py
    python benchmark.py --size 9     # à partir de quelle taille l'exercice 3 gagne-t-il ?

La durée du GPU est celle du noyau, sans les transferts ni la compilation. Sur
le simulateur (sim), les durées n'ont aucun sens.
"""

from __future__ import annotations

from exo1 import Exercise1
from exo2 import Exercise2
from exo3 import Exercise3
from opp.gpu_benchmark import compare_with_numpy
from student.exo1 import LinearFilterWork
from student.exo2 import BlockFilterWork
from student.exo3 import SeparableFilterWork

if __name__ == "__main__":
    compare_with_numpy([
        Exercise1("1 (grille à une dimension)", LinearFilterWork()),
        Exercise2("2 (grille à deux dimensions)", BlockFilterWork()),
        Exercise3("3 (filtre séparable)", SeparableFilterWork()),
    ], "--width", "2048", "--height", "2048")
