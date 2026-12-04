"""Costanti e tipi comuni a piu' moduli."""
from __future__ import annotations

from enum import Enum

# i 14 canali dell'Emotiv EPOC X, nell'ordine usato in tutto il programma (e in eeg.csv)
EPOC_CHANNELS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]


class Phase(Enum):
    """Le fasi di una sessione di registrazione, nell'ordine in cui avvengono."""
    WARM_UP = "assestamento"        # si stimano il ritmo dell'EEG e gli occhi aperti
    CALIBRATION = "calibrazione"    # PRONTO: si aspetta il gesto (4 chiusure degli occhi)
    ACQUISITION = "acquisizione"    # registrazione in corso

    def __str__(self) -> str:
        return self.value
