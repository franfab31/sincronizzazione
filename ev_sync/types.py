"""Le strutture dati che i moduli si passano tra loro."""
from __future__ import annotations

from dataclasses import dataclass, field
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


@dataclass
class InfoFrame:
    """Un frame video come lo vede l'allineatore."""
    id: int = 0        # numero del frame (dalla camera)
    t_c: float = 0.0   # istante del frame, gia' portato nel tempo dell'EEG [s]
    t_a: float = 0.0   # istante in cui il frame e' entrato nell'allineatore [s]


@dataclass
class EegWindow:
    """Il pezzo di EEG che appartiene a un frame: i campioni con etichetta in [t0, t1)."""
    t0: float = 0.0
    t1: float = 0.0
    channels: int = 0
    t: list[float] = field(default_factory=list)            # etichetta di ogni campione [s]
    n: list[int] = field(default_factory=list)              # numero di ogni campione
    data: list[list[float]] = field(default_factory=list)   # i valori dei canali, una riga per campione

    def size(self) -> int:
        """Quanti campioni contiene."""
        return len(self.t)


@dataclass
class OutputAligned:
    """Una consegna dell'allineatore: un frame con il suo EEG."""
    frame: InfoFrame = field(default_factory=InfoFrame)
    eeg: EegWindow = field(default_factory=EegWindow)
    complete: bool = True    # False se manca EEG (arrivato troppo tardi o perso)
    emit_time: float = 0.0   # istante della consegna [s]
    # (AlignerVeloce) campioni arrivati dopo che il LORO frame era gia' uscito, incompleto, per il
    # tetto sulla latenza: (id_frame, etichetta, n, valori). Il flusso live li ha persi, ma il Writer
    # li scrive lo stesso in eeg.csv con il frame giusto, cosi' il file resta completo.
    late: list = field(default_factory=list)
