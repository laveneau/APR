"""Les mesures du TP, lancées par ``benchmark.py`` avec ``mpiexec``."""

from __future__ import annotations

from exo3 import Exercise3
from exo4 import Exercise4
from exo5 import Exercise5
from opp.mpi_measures import print_measures
from student.exo3 import SimpleBroadcast
from student.exo4 import PipelinedBroadcast
from student.exo5 import PiOnRing

if __name__ == "__main__":
    print_measures([Exercise3("3 (diffusion simple)", SimpleBroadcast()),
                    Exercise4("4 (diffusion par paquets)", PipelinedBroadcast()),
                    Exercise5("5 (pi)", PiOnRing())])
