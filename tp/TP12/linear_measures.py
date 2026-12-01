"""Les mesures du TP, lancées par ``benchmark.py`` avec ``mpiexec``."""

from __future__ import annotations

from exo2 import Exercise2
from exo3 import Exercise3
from exo4 import Exercise4
from exo5 import Exercise5
from exo6 import Exercise6
from opp.mpi_measures import print_measures
from student.exo2 import GatherProduct
from student.exo3 import RotatingProduct
from student.exo4 import SimpleSolver
from student.exo5 import ForwardingSolver
from student.exo6 import CyclicSolver

if __name__ == "__main__":
    print_measures([Exercise2("2 (produit, X rassemblé)", GatherProduct()),
                    Exercise3("3 (produit, X en rotation)", RotatingProduct()),
                    Exercise4("4 (système, calculer puis transmettre)", SimpleSolver()),
                    Exercise5("5 (système, transmettre puis calculer)", ForwardingSolver()),
                    Exercise6("6 (système, répartition cyclique)", CyclicSolver())])
