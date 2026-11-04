from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class CameraFrame:
    id: int = 0
    t_arrival: float = 0.0
    t_camera: float = -1.0
    img: Any = None


class CameraSource(ABC):
    @abstractmethod
    def open(self) -> bool:
        pass

    @abstractmethod
    def read(self) -> CameraFrame | None:
        pass

    @abstractmethod
    def fps(self) -> float:
        pass

    @abstractmethod
    def name(self) -> str:
        pass

    def close(self) -> None:
        pass
