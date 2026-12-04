"""EEG: dal contatore del caschetto al numero del campione n e al suo istante (etichetta).

Ogni pacchetto dell'EPOC X porta un contatore che va da 0 a modulus-1 e poi ricomincia.
Da qui ricostruiamo n, il numero progressivo del campione (0, 1, 2, ... senza ricominciare):
  - quanti passi ha fatto il contatore dall'ultimo pacchetto (d);
  - quanti giri interi possono essere passati, dal tempo trascorso (k);
  - n aumenta di d + k*modulus.
Poi la retta dal basso su (n, arrivo) da' l'istante di ogni campione senza il "ballo" dei ritardi.

LIMITE: se la consegna si ferma per piu' di mezzo giro del contatore (modulus / (2*rate): 0,5 s
per l'EPOC X, 256 e 256 Hz) e poi i campioni arrivano tutti insieme, si puo' contare un giro di
troppo. Per questo registra.py, oltre 0,5 s senza EEG, chiude la parte e rifa' la calibrazione.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from .lower_envelope import LowerEnvelopeFit


def llround(x: float) -> int:
    """Arrotonda all'intero piu' vicino, le meta' lontano da zero (come std::llround in C++).
    Non si usa round() di Python perche' arrotonda le meta' al numero pari (round(2.5) == 2)."""
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


@dataclass
class PacketTimerConfig:
    rate_hz: float = 256.0      # frequenza dichiarata del caschetto (128 o 256)
    modulus: int = 256          # il contatore va da 0 a modulus-1 (EPOC X: 256)
    window_s: float = 60.0      # la retta usa gli ultimi window_s secondi
    block_size: int = 32        # nella retta entra 1 punto ogni block_size pacchetti (il piu' veloce)
    stable_ppm: float = 10.0    # "ritmo stabile": la frequenza stimata varia meno di stable_ppm...
    stable_span_s: float = 5.0  # ...negli ultimi stable_span_s secondi


class PacketTimer:
    def __init__(self, cfg: PacketTimerConfig | None = None):
        self.cfg = cfg if cfg is not None else PacketTimerConfig()

        # l'ultimo pacchetto arrivato in ordine
        self._started = False
        self._last_counter = 0
        self._last_arrival = 0.0
        self._n = -1
        self._t0 = 0.0          # arrivo del primo pacchetto (etichette prima che ci sia la retta)

        # retta dal basso su (n, arrivo)
        self._fit = LowerEnvelopeFit(self.cfg.window_s * self.cfg.rate_hz)
        self._block_count = 0
        self._block_best_n = 0
        self._block_best_arrival = 0.0
        self._rate_hist = deque()   # (arrivo, frequenza stimata) degli ultimi stable_span_s secondi

    # ------------------------------------------------------------- un pacchetto
    def push(self, counter: int, arrival: float) -> int:
        """Un pacchetto con il suo contatore e l'istante di arrivo: restituisce il suo n
        (-1 se e' un duplicato da scartare)."""
        if not self._started:
            return self._first_packet(counter, arrival)
        delta = self._steps(counter, arrival)
        if delta == 0:
            return -1                   # duplicato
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
        """Di quanti campioni si e' andati avanti dall'ultimo pacchetto in ordine."""
        M = self.cfg.modulus
        d = (counter - self._last_counter) % M                      # passi del contatore (0..M-1)
        expected = (arrival - self._last_arrival) / self.period()   # passi secondo il tempo
        k = max(-1, llround((expected - d) / M))                    # giri interi in piu'
        return d + k * M

    def _late_packet(self, delta: int) -> int:
        """Un pacchetto arrivato dopo uno successivo: prende il suo posto, indietro."""
        n = self._n + delta
        return n if n >= 0 else -1

    def _new_packet(self, counter: int, arrival: float, delta: int) -> int:
        self._n += delta
        self._last_counter = counter
        self._last_arrival = arrival
        self._add_point(arrival)
        return self._n

    # ------------------------------------------------------------- etichette e ritmo
    def label(self, n: int) -> float:
        """L'istante (etichetta) del campione n, sull'orologio comune."""
        if self._fit.valid():
            return self._fit.eval(n)
        return self._t0 + n * self.period()

    def period(self) -> float:
        """Tempo tra due campioni [s]: la pendenza della retta, o 1/rate_hz se manca o e' assurda."""
        nominal = 1.0 / self.cfg.rate_hz
        if not self._fit.valid():
            return nominal
        s = self._fit.slope()
        if not (s > 0.0) or abs(s / nominal - 1.0) > 0.01:
            return nominal
        return s

    def rate_hz(self) -> float:
        """Frequenza stimata [Hz]."""
        return 1.0 / self.period()

    def _add_point(self, arrival: float) -> None:
        """Ogni block_size pacchetti, il piu' veloce del blocco entra nella retta."""
        T = 1.0 / self.cfg.rate_hz
        # il piu' veloce: quello con l'inizio stimato (arrivo - n*T) piu' piccolo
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
        """True se la frequenza stimata e' ferma (entro stable_ppm) da stable_span_s secondi."""
        if len(self._rate_hist) < 3:
            return False
        if self._rate_hist[-1][0] - self._rate_hist[0][0] < 0.9 * self.cfg.stable_span_s:
            return False
        rates = [r for _, r in self._rate_hist]
        lo, hi = min(rates), max(rates)
        return (hi - lo) / hi * 1e6 < self.cfg.stable_ppm
