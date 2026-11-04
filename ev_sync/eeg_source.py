from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

from pylsl import StreamInlet, resolve_byprop

from .clock import local_clock
from .packet_timer import PacketTimer, PacketTimerConfig
from .types import EPOC_CHANNELS


@dataclass
class EegSample:
    n: int
    arrival: float
    values: list[float]
    ts_lsl: float


def channel_labels(info) -> list[str]:
    labels = []
    ch = info.desc().child("channels").child("channel")
    while not ch.empty():
        labels.append(ch.child_value("label"))
        ch = ch.next_sibling()
    return labels


class EegSource:
    def __init__(self, stream_type: str = "EEG", buffer_s: float = 30.0, timeout: float = 5.0,
                 modulus: int = 128, stable_ppm: float = 200.0, stable_span_s: float = 2.0):
        streams = resolve_byprop("type", stream_type, timeout=timeout)
        if not streams:
            raise RuntimeError(f"nessuno stream LSL di tipo '{stream_type}': il caschetto e' acceso e trasmette?")
        info = streams[0]
        self.name = info.name()
        self.nominal_hz = info.nominal_srate()


        self._inlet = StreamInlet(info)
        labels = channel_labels(self._inlet.info(timeout=timeout))

        bassi = [l.lower() for l in labels]

        def indice(nome: str) -> int:
            n = nome.lower()
            return bassi.index(n) if n in bassi else -1

        i_counter = indice("COUNTER")
        i_channels = [indice(c) for c in EPOC_CHANNELS]
        if i_counter >= 0 and all(i >= 0 for i in i_channels):

            self._i_counter = i_counter
            self._i_channels = i_channels
        elif not labels and info.channel_count() >= len(EPOC_CHANNELS) + 1:

            self._i_counter = info.channel_count() - 1
            self._i_channels = list(range(len(EPOC_CHANNELS)))
        else:
            raise RuntimeError(f"lo stream '{self.name}' non ha COUNTER e i 14 canali (etichette: {labels})")

        self._timer = PacketTimer(PacketTimerConfig(rate_hz=self.nominal_hz, modulus=modulus,
                                                    stable_ppm=stable_ppm, stable_span_s=stable_span_s))
        self._buffer = deque(maxlen=int(buffer_s * self.nominal_hz))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)


    def start(self) -> None:
        self._inlet.open_stream(timeout=5.0)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


    def _run(self) -> None:
        while not self._stop.is_set():
            values, ts = self._inlet.pull_sample(timeout=0.5)
            if not values:
                continue
            arrival = local_clock()
            with self._lock:
                n = self._timer.push(int(values[self._i_counter]), arrival)
                if n >= 0:
                    canali = [values[i] for i in self._i_channels]
                    self._buffer.append(EegSample(n, arrival, canali, ts))


    def stable(self) -> bool:
        with self._lock:
            return self._timer.stable()

    def rate_hz(self) -> float:
        with self._lock:
            return self._timer.rate_hz()

    def label(self, n: int) -> float:
        with self._lock:
            return self._timer.label(n)

    def lost(self) -> int:
        with self._lock:
            return self._timer.lost()

    def snapshot(self) -> list[EegSample]:
        with self._lock:
            return list(self._buffer)

    def since(self, n: int) -> list[EegSample]:
        nuovi = []
        with self._lock:
            for s in reversed(self._buffer):
                if s.n <= n:
                    break
                nuovi.append(s)
        nuovi.reverse()
        return nuovi
