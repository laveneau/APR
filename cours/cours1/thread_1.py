"""Premier exemple : lancer deux threads, puis attendre leur fin (cours 1, §2.1)."""

import threading


def foo() -> None:
    print("I'm doing foo things ...")


def bar(x: int) -> None:
    print(f"I'm doing bar({x}) things ...")


def main() -> None:
    print("main thread is launching foo and bar threads ...")
    first = threading.Thread(target=foo)  # foo()
    second = threading.Thread(target=bar, args=(0,))  # bar(0)
    first.start()  # un Thread ne démarre qu'à l'appel de start()
    second.start()
    print("main, foo and bar now execute concurrently ...")
    first.join()  # attend la fin de first
    second.join()
    print("foo and bar completed.")


if __name__ == "__main__":
    main()
