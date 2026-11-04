from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from .lower_envelope import LowerEnvelopeFit


def llround(x: float) -> int:
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


@dataclass
class PacketTimerConfig:
    rate_hz: float = 256.0
    modulus: int = 128
    window_s: float = 60.0
    block_size: int = 32
    stable_ppm: float = 10.0
    stable_span_s: float = 5.0


class PacketTimer:
    def __init__(self, cfg: PacketTimerConfig | None = None):
        self.cfg = cfg if cfg is not None else PacketTimerConfig()


        self._started = False
        self._last_counter = 0
        self._last_arrival = 0.0
        self._n = -1
        self._t0 = 0.0


        self._lost = 0
        self._late = 0
        self._duplicates = 0
        self._wraps = 0


        self._fit = LowerEnvelopeFit(self.cfg.window_s * self.cfg.rate_hz)
        self._block_count = 0
        self._block_best_n = 0
        self._block_best_arrival = 0.0
        self._rate_hist = deque()


    def last_index(self) -> int:
        return self._n

    def lost(self) -> int:
        return self._lost

    def late(self) -> int:
        return self._late

    def duplicates(self) -> int:
        return self._duplicates

    def wraps_recovered(self) -> int:
        return self._wraps


    def push(self, counter: int, arrival: float) -> int:
        if not self._started:
            return self._first_packet(counter, arrival)
        delta = self._steps(counter, arrival)
        if delta == 0:
            self._duplicates += 1
            return -1
        if delta < 0:
            return self._late_packet(delta)
        return self._new_packet(counter, arrival, delta)

    def _first_packet(self, counter: int, arrival: float) -> int:
        self._started = True
        self._n = 0
        self._last_counter = counter
        self._last_arrival = arrival
        self._t0 = arrival
        self._add_point(arrival)
        return self._n

    def _steps(self, counter: int, arrival: float) -> int:
        M = self.cfg.modulus
        d = (counter - self._last_counter) % M
        expected = (arrival - self._last_arrival) / self.period()
        k = llround((expected - d) / M)
        if k < -1:
            k = -1
        if k > 0:
            self._wraps += k
        return d + k * M

    def _late_packet(self, delta: int) -> int:
        n = self._n + delta
        if n < 0:
            return -1
        self._late += 1
        if self._lost > 0:
            self._lost -= 1
        return n

    def _new_packet(self, counter: int, arrival: float, delta: int) -> int:
        self._lost += delta - 1
        self._n += delta
        self._last_counter = counter
        self._last_arrival = arrival
        self._add_point(arrival)
        return self._n


    def label(self, n: int) -> float:
        if self._fit.valid():
            return self._fit.eval(n)
        return self._t0 + n * self.period()

    def period(self) -> float:
        nominal = 1.0 / self.cfg.rate_hz
        if not self._fit.valid():
            return nominal
        s = self._fit.slope()
        if not (s > 0.0) or abs(s / nominal - 1.0) > 0.01:
            return nominal
        return s

    def rate_hz(self) -> float:
        return 1.0 / self.period()

    def _add_point(self, arrival: float) -> None:
        T = 1.0 / self.cfg.rate_hz

        if (self._block_count == 0 or
                arrival - self._n * T < self._block_best_arrival - self._block_best_n * T):
            self._block_best_n = self._n
            self._block_best_arrival = arrival
        self._block_count += 1
        if self._block_count < self.cfg.block_size and self._fit.valid():
            return
        self._fit.add(self._block_best_n, self._block_best_arrival)
        self._block_count = 0
        if not self._fit.fit():
            return
        self._rate_hist.append((arrival, self.rate_hz()))
        while self._rate_hist[0][0] < arrival - self.cfg.stable_span_s:
            self._rate_hist.popleft()

    def stable(self) -> bool:
        if len(self._rate_hist) < 3:
            return False
        if self._rate_hist[-1][0] - self._rate_hist[0][0] < 0.9 * self.cfg.stable_span_s:
            return False
        rates = [r for _, r in self._rate_hist]
        lo, hi = min(rates), max(rates)
        return (hi - lo) / hi * 1e6 < self.cfg.stable_ppm
