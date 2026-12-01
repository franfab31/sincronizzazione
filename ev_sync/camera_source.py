"""Video: che cos'e' una camera per il resto del programma.

Il programma usa solo questa interfaccia; la camera concreta e' OrbbecSource (Orbbec Gemini 335,
SDK Orbbec). L'interfaccia resta separata cosi' da poter aggiungere altre camere in futuro senza
toccare il resto del programma.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class CameraFrame:
    id: int = 0             # numero del frame ricevuto, da 0
    t_arrival: float = 0.0  # istante di arrivo al PC, sull'orologio comune [s]
    t_camera: float = -1.0  # tempo del frame secondo la camera [s]; < 0 se la camera non lo da'
    img: Any = None         # l'immagine (array numpy di OpenCV, colori in ordine BGR)


class CameraSource(ABC):
    @abstractmethod
    def open(self) -> bool:
        """Apre la camera; False se non ci riesce."""

    @abstractmethod
    def read(self) -> CameraFrame | None:
        """Aspetta il prossimo frame; None se la camera non ne da' piu'."""

    @abstractmethod
    def fps(self) -> float:
        """Frame al secondo dichiarati."""

    @abstractmethod
    def name(self) -> str:
        """Nome per i messaggi."""

    def close(self) -> None:
        """Chiude la camera."""
