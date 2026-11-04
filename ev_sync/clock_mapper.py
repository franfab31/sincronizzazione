from __future__ import annotations

from .lower_envelope import LowerEnvelopeFit


class ClockMapper:
    def __init__(self, window_s: float = 60.0):
        self._fit = LowerEnvelopeFit(window_s)
        self._has_first = False
        self._first_offset = 0.0

    def observe(self, t_camera: float, arrival: float) -> None:
        if not self._has_first:
            self._first_offset = arrival - t_camera
            self._has_first = True
        self._fit.add(t_camera, arrival)
        self._fit.fit()

    def map(self, t_camera: float) -> float:
        if self._fit.valid():
            return self._fit.eval(t_camera)
        return t_camera + self._first_offset

    def valid(self) -> bool:
        return self._fit.valid()

    def drift_ppm(self) -> float:
        if not self._fit.valid() or self._fit.slope() <= 0.0:
            return 0.0
        return (1.0 / self._fit.slope() - 1.0) * 1e6
