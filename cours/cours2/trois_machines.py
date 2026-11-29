"""Un algorithme PRAM, trois machines (cours 2, section 4).

L'algorithme reçoit la machine en paramètre : on le met au point sur le
simulateur, qui vérifie le modèle et compte les pas, puis on l'exécute tel quel
sur des threads et sur un GPU.

    python trois_machines.py                     # trace sur l'exemple du cours
    python trois_machines.py --size 1000000 --device metal
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from cours.cours2.saut_de_pointeurs import (
    distance_to_end,
    list_from_order,
)
from unipram import PRAM, GpuPRAM, Model, SimulatedPRAM, ThreadedPRAM
from unipram.observers import TraceRecorder


def show_trace(recorder: TraceRecorder) -> None:
    """Les tableaux après chaque pas, comme dans les tableaux du
    cours."""
    records = recorder.records
    states = [records[0].before, *(r.after or {} for r in records)]
    for number, arrays in enumerate(states):
        print(f"après {number} pas :" if number else "au départ :")
        for name, values in arrays.items():
            print(f"    {name:>5} = {values.tolist()}")


def timed(
    machine: PRAM, successors: np.ndarray
) -> tuple[list[int], float]:
    start = time.perf_counter()
    result = distance_to_end(machine, successors)
    return result, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--size",
        type=int,
        default=0,
        help="taille de la liste (0 : exemple du cours)",
    )
    parser.add_argument(
        "--device", default="sim", help="sim, metal, cuda ou opencl"
    )
    parser.add_argument(
        "--threads", type=int, default=None, help="nombre de threads"
    )
    options = parser.parse_args()

    # l'exemple du cours : 0 -> 2 -> 7 -> 3 -> 4 -> 1 -> 6 -> 5
    if options.size == 0:
        recorder = TraceRecorder()
        simulator = SimulatedPRAM(Model.CREW, observers=[recorder])
        distance_to_end(
            simulator, list_from_order([0, 2, 7, 3, 4, 1, 6, 5])
        )
        show_trace(recorder)
        print(
            simulator.costs(),
            "; modèle le plus faible :",
            simulator.statistics.weakest_model().name,
        )
        return

    successors = list_from_order(
        np.random.default_rng(0).permutation(options.size).tolist()
    )
    expected, _ = (
        timed(SimulatedPRAM(Model.CREW), successors)
        if options.size <= 10_000
        else (None, 0.0)
    )
    for name, machine in [
        ("threads", ThreadedPRAM(nb_threads=options.threads)),
        ("gpu", GpuPRAM(device=options.device)),
    ]:
        with machine:
            result, duration = timed(machine, successors)
        costs = machine.costs()
        print(f"{name:>8} : {duration * 1e3:8.1f} ms, {costs}", end="")
        if expected is not None:
            same = result == expected
            print(
                "  (identique au simulateur)" if same else "  ERREUR",
                end="",
            )
        print()


if __name__ == "__main__":
    main()
