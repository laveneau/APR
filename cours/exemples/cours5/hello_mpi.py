"""Premier programme MPI (cours 5, section 4.1).

mpiexec -n 4 python -m exemples.cours5.hello_mpi
"""

from mpi4py import MPI  # l'import démarre MPI


def main() -> None:
    """Chaque processus affiche son rang et sa machine."""
    comm = MPI.COMM_WORLD  # le groupe de tous les processus
    rank = comm.Get_rank()  # mon numéro, de 0 à size - 1
    size = comm.Get_size()  # le nombre de processus
    name = MPI.Get_processor_name()
    print(f"Bonjour de {name}, processus {rank} sur {size}")


if __name__ == "__main__":
    main()  # MPI est arrêté automatiquement à la fin du programme
