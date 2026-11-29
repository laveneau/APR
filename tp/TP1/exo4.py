"""Exercice 4 : pi avec un moniteur.

    python exo4.py --threads 8
"""

from __future__ import annotations

import threading

from opp.concurrency import SlowNumber
from opp.exercise import run_as_script
from pi_exercise import PiExercise


class Exercise4(PiExercise):
    def check(self) -> bool:
        return super().check() and self.check_monitor(8)

    def check_monitor(self, nb_threads: int) -> bool:
        """Le moniteur doit être correct tout seul, sans verrou extérieur."""
        monitor = self.student.create_monitor()
        threads = [threading.Thread(target=monitor.add, args=(SlowNumber(1.0),))
                   for _ in range(nb_threads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if monitor.get() != nb_threads:
            self.say(f"\tle moniteur perd des additions : {monitor.get()} au lieu de {nb_threads}")
            return False
        return True


if __name__ == "__main__":
    from student.exo4 import PiWithMonitor

    run_as_script(Exercise4("4 (moniteur)", PiWithMonitor()))
