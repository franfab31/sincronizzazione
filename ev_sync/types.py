from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


EPOC_CHANNELS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]


class Phase(Enum):
    WARM_UP = "assestamento"
    CALIBRATION = "calibrazione"
    ACQUISITION = "acquisizione"

    def __str__(self) -> str:
        return self.value


@dataclass
class InfoFrame:
    id: int = 0
    t_c: float = 0.0
    t_a: float = 0.0


@dataclass
class EegWindow:
    t0: float = 0.0
    t1: float = 0.0
    channels: int = 0
    t: list[float] = field(default_factory=list)
    n: list[int] = field(default_factory=list)
    data: list[list[float]] = field(default_factory=list)

    def size(self) -> int:
        return len(self.t)


@dataclass
class OutputAligned:
    frame: InfoFrame = field(default_factory=InfoFrame)
    eeg: EegWindow = field(default_factory=EegWindow)
    complete: bool = True
    emit_time: float = 0.0
