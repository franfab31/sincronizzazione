from __future__ import annotations

from collections import deque

from .types import EegWindow, InfoFrame, OutputAligned


class Aligner:
    def __init__(self, offset: float, rate_hz: float, channels: int = 14, max_wait_s: float = 0.5):
        self.offset = offset
        self.rate_hz = rate_hz
        self.channels = channels
        self.max_wait_s = max_wait_s
        self._frames = deque()
        self._eeg = deque()
        self._t_last = float("-inf")
        self._dt = 1.0 / 30.0

    def add_frame(self, frame_id: int, t_video: float, now: float) -> None:
        self._frames.append(InfoFrame(frame_id, t_video + self.offset, now))

    def add_eeg(self, t: float, n: int, values: list[float]) -> None:
        self._eeg.append((t, n, values))
        self._t_last = max(self._t_last, t)

    def pop_ready(self, now: float) -> list[OutputAligned]:
        out = []
        while len(self._frames) >= 2:
            f, g = self._frames[0], self._frames[1]
            arrivato = self._t_last >= g.t_c
            scaduto = now - g.t_c > self.max_wait_s
            if not (arrivato or scaduto):
                break
            self._frames.popleft()
            self._dt = g.t_c - f.t_c
            out.append(self._deliver(f, f.t_c, g.t_c, arrivato, now))
        return out

    def flush(self, now: float) -> list[OutputAligned]:
        out = self.pop_ready(now)
        if self._frames:
            f = self._frames.popleft()
            t1 = f.t_c + self._dt
            out.append(self._deliver(f, f.t_c, t1, self._t_last >= t1, now))
        return out

    def _deliver(self, f: InfoFrame, t0: float, t1: float, complete: bool, now: float) -> OutputAligned:
        while self._eeg and self._eeg[0][0] < t0:
            self._eeg.popleft()
        w = EegWindow(t0, t1, self.channels)
        while self._eeg and self._eeg[0][0] < t1:
            t, n, v = self._eeg.popleft()
            w.t.append(t)
            w.n.append(n)
            w.data.append(v)
        attesi = int((t1 - t0) * self.rate_hz)
        return OutputAligned(f, w, complete and w.size() >= attesi, now)
