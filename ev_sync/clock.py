"""L'orologio comune: tutti gli istanti del programma (EEG, frame, eventi) sono letti da qui.

E' l'orologio di LSL (pylsl.local_clock), lo stesso degli stream del caschetto: caschetto e camera
sono misurati con la stessa "ora". E' monotono (non torna mai indietro, non cambia se si sposta
l'ora del PC) e conta in secondi.
"""
from pylsl import local_clock  # noqa: F401
