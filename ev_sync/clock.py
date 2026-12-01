"""L'orologio comune: tutti gli istanti del programma (EEG, frame, eventi) sono letti da qui.

Si usa l'orologio di LSL (pylsl.local_clock): e' lo stesso che usano gli stream del caschetto,
quindi caschetto e camera sono misurati con la stessa "ora". E' un orologio monotono
(non torna mai indietro, non cambia se si sposta l'ora del PC) e conta in secondi.
Se pylsl non e' installato si ripiega su time.perf_counter(), che ha le stesse proprieta'
ma non e' quello degli stream LSL.
"""
import time

try:
    import pylsl

    def local_clock() -> float:
        """Istante attuale in secondi."""
        return pylsl.local_clock()

    CLOCK_NAME = "pylsl.local_clock"
except ImportError:

    def local_clock() -> float:
        """Istante attuale in secondi."""
        return time.perf_counter()

    CLOCK_NAME = "time.perf_counter"
