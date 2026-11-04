import time

try:
    import pylsl

    def local_clock() -> float:
        return pylsl.local_clock()

    CLOCK_NAME = "pylsl.local_clock"
except ImportError:

    def local_clock() -> float:
        return time.perf_counter()

    CLOCK_NAME = "time.perf_counter"
