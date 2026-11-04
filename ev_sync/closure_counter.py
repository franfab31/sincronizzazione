from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass
class Closure:
    t_close: float
    t_open: float

    @property
    def duration(self) -> float:
        return self.t_open - self.t_close


def _crossing(t0: float, v0: float, t1: float, v1: float, level: float) -> float:
    if v1 == v0:
        return t1
    return t0 + (level - v0) / (v1 - v0) * (t1 - t0)


class ClosureCounter:
    def __init__(self, n_required: int = 4, close_ratio: float = 0.4, open_ratio: float = 0.7,
                 min_closed_s: float = 0.4, max_closed_s: float = 6.0, max_gap_s: float = 8.0,
                 baseline_s: float = 5.0):
        self.n_required = n_required
        self.close_ratio = close_ratio
        self.open_ratio = open_ratio
        self.min_closed_s = min_closed_s
        self.max_closed_s = max_closed_s
        self.max_gap_s = max_gap_s
        self.baseline_s = baseline_s

        self._open_values = deque()
        self._closed = False
        self._t_close = 0.0
        self._t_open = 0.0
        self._prev = None
        self._sequence: list[Closure] = []
        self._not_before = None
        self.closures: list[Closure] = []

    def baseline(self) -> float | None:
        if len(self._open_values) < 10:
            return None
        v = sorted(e for _, e in self._open_values)
        return v[len(v) // 2]

    def count(self) -> int:
        return len(self._sequence)

    def push(self, t: float, ear: float | None) -> list[Closure] | None:
        if ear is None:

            if self._prev is not None and t - self._prev[0] > 0.5:
                self._sequence.clear()
                if self._closed:
                    self._t_open = t
                self._closed = False
            return None

        base = self.baseline()
        result = None
        if base is not None and self._prev is not None:
            t_prev, e_prev = self._prev
            if not self._closed and ear < self.close_ratio * base:
                self._closed = True
                self._t_close = _crossing(t_prev, e_prev, t, ear, self.close_ratio * base)
            elif self._closed and ear > self.open_ratio * base:
                self._closed = False
                self._t_open = _crossing(t_prev, e_prev, t, ear, self.open_ratio * base)
                result = self._closure_done(Closure(self._t_close, self._t_open))

        if self._sequence and not self._closed and t - self._sequence[-1].t_open > self.max_gap_s:
            self._sequence.clear()

        if not self._closed and (base is None or ear > self.open_ratio * base):
            self._open_values.append((t, ear))
            while self._open_values[0][0] < t - self.baseline_s:
                self._open_values.popleft()

        self._prev = (t, ear)
        return result

    def is_closed(self) -> bool:
        return self._closed

    def closed_since(self) -> float:
        return self._t_close

    def opened_at(self) -> float:
        return self._t_open

    def reset_sequence(self, t: float | None = None) -> None:
        self._sequence.clear()
        self._not_before = t

    def _closure_done(self, c: Closure) -> list[Closure] | None:
        if c.duration < self.min_closed_s:
            return None
        if c.duration > self.max_closed_s:
            self._sequence.clear()
            return None
        self.closures.append(c)
        if self._not_before is not None and c.t_close < self._not_before:
            return None
        if self._sequence and c.t_close - self._sequence[-1].t_open > self.max_gap_s:
            self._sequence.clear()
        self._sequence.append(c)
        if len(self._sequence) == self.n_required:
            done = list(self._sequence)
            self._sequence.clear()
            return done
        return None


def fronte_ear(t: list[float], ear: list[float | None], t_soglia: float, segno: int = -1,
               prima_s: float = 0.4, dopo_s: float = 0.1) -> float | None:
    tratti = []
    prec = None
    for ti, e in zip(t, ear):
        if ti < t_soglia - prima_s - 0.1:
            continue
        if ti > t_soglia + dopo_s + 0.1:
            break
        if e is None:
            prec = None
            continue
        if prec is not None and 0 < ti - prec[0] < 0.1:
            m = 0.5 * (ti + prec[0])
            if t_soglia - prima_s <= m <= t_soglia + dopo_s:
                tratti.append((m, segno * (e - prec[1]) / (ti - prec[0])))
        prec = (ti, e)
    if not tratti:
        return None
    k = max(range(len(tratti)), key=lambda i: tratti[i][1])
    tk = tratti[k][0]
    if 0 < k < len(tratti) - 1:
        y0, y1, y2 = tratti[k - 1][1], tratti[k][1], tratti[k + 1][1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            spost = max(-0.5, min(0.5, 0.5 * (y0 - y2) / den))
            passo = 0.5 * (tratti[k + 1][0] - tratti[k - 1][0])
            tk += spost * passo
    return tk
