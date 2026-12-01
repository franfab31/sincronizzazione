"""Video: chiusure degli occhi dall'EAR, e il gesto di avvio (4 chiusure di fila).

Per ogni frame si passa l'EAR a push(). Il contatore:
  - impara il valore "occhi aperti" (linea di base: mediana degli ultimi baseline_s secondi);
  - dichiara gli occhi chiusi quando l'EAR scende sotto close_ratio x base, e riaperti quando
    risale sopra open_ratio x base (due soglie diverse = isteresi: il rumore non fa scattare nulla);
  - ricava l'istante di ogni fronte interpolando tra i due frame a cavallo della soglia;
  - tiene le chiusure "volontarie" (tra min_closed_s e max_closed_s) e scarta i battiti;
  - quando ci sono n_required chiusure volontarie con pause non oltre max_gap_s, restituisce il gesto.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass
class Closure:
    t_close: float   # istante in cui gli occhi si chiudono [s]
    t_open: float    # istante in cui si riaprono [s]

    @property
    def duration(self) -> float:
        """Durata della chiusura [s]."""
        return self.t_open - self.t_close


def _crossing(t0: float, v0: float, t1: float, v1: float, level: float) -> float:
    """Istante in cui il segnale passa per 'level' tra (t0, v0) e (t1, v1), interpolando in linea retta."""
    if v1 == v0:
        return t1
    return t0 + (level - v0) / (v1 - v0) * (t1 - t0)


class ClosureCounter:
    def __init__(self, n_required: int = 4, close_ratio: float = 0.4, open_ratio: float = 0.7,
                 min_closed_s: float = 0.4, max_closed_s: float = 6.0, max_gap_s: float = 8.0,
                 baseline_s: float = 5.0):
        self.n_required = n_required        # chiusure che formano il gesto
        self.close_ratio = close_ratio      # chiusi sotto il 40% del valore aperto
        self.open_ratio = open_ratio        # riaperti sopra il 70%
        self.min_closed_s = min_closed_s    # sotto: battito spontaneo, non conta
        self.max_closed_s = max_closed_s    # sopra: non e' il gesto, si ricomincia
        self.max_gap_s = max_gap_s          # pausa massima tra due chiusure del gesto
        self.baseline_s = baseline_s        # secondi usati per la linea di base

        self._open_values = deque()         # (t, EAR) a occhi aperti, per la linea di base
        self._closed = False                # occhi chiusi adesso?
        self._t_close = 0.0                 # inizio della chiusura in corso
        self._t_open = 0.0                  # ultima riapertura
        self._prev = None                   # frame precedente (t, EAR)
        self._sequence: list[Closure] = []  # chiusure volontarie del gesto in corso
        self._not_before = None             # le chiusure iniziate prima di questo istante non contano
        self.closures: list[Closure] = []   # tutte le chiusure volontarie viste (per i riepiloghi)

    def baseline(self) -> float | None:
        """EAR a occhi aperti (mediana dei valori recenti); None finche' non ci sono abbastanza frame."""
        if len(self._open_values) < 10:
            return None
        v = sorted(e for _, e in self._open_values)
        return v[len(v) // 2]

    def count(self) -> int:
        """Quante chiusure del gesto sono state fatte finora."""
        return len(self._sequence)

    def push(self, t: float, ear: float | None) -> list[Closure] | None:
        """Un frame (istante t, EAR; None se non c'e' il volto). Restituisce le n_required chiusure
        del gesto quando il gesto e' completo, altrimenti None."""
        if ear is None:
            # volto perso per piu' di mezzo secondo: si ricomincia il gesto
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
            self._sequence.clear()   # pausa troppo lunga: il gesto ricomincia

        if not self._closed and (base is None or ear > self.open_ratio * base):
            self._open_values.append((t, ear))   # occhi aperti: entra nella linea di base
            while self._open_values[0][0] < t - self.baseline_s:
                self._open_values.popleft()

        self._prev = (t, ear)
        return result

    def is_closed(self) -> bool:
        return self._closed

    def closed_since(self) -> float:
        """Istante in cui e' iniziata la chiusura in corso (o l'ultima)."""
        return self._t_close

    def opened_at(self) -> float:
        """Istante dell'ultima riapertura."""
        return self._t_open

    def reset_sequence(self, t: float | None = None) -> None:
        """Ricomincia il conteggio del gesto (la linea di base resta). Con t, anche una chiusura
        gia' in corso adesso (iniziata prima di t) non conta."""
        self._sequence.clear()
        self._not_before = t

    def _closure_done(self, c: Closure) -> list[Closure] | None:
        if c.duration < self.min_closed_s:
            return None                  # battito spontaneo
        if c.duration > self.max_closed_s:
            self._sequence.clear()       # troppo lunga: non e' il gesto
            return None
        self.closures.append(c)
        if self._not_before is not None and c.t_close < self._not_before:
            return None                  # iniziata prima del reset
        if self._sequence and c.t_close - self._sequence[-1].t_open > self.max_gap_s:
            self._sequence.clear()       # troppo lontana dalla precedente: nuovo gesto
        self._sequence.append(c)
        if len(self._sequence) == self.n_required:
            done = list(self._sequence)
            self._sequence.clear()
            return done
        return None


def fronte_ear(t: list[float], ear: list[float | None], t_soglia: float, segno: int = -1,
               prima_s: float = 0.4, dopo_s: float = 0.1) -> float | None:
    """L'istante di MASSIMA PENDENZA dell'EAR vicino a un fronte gia' trovato con le soglie
    (t_soglia = t_close o t_open di una Closure). segno = -1 per la chiusura (l'EAR scende),
    +1 per la riapertura. La soglia al 40% / 70% cade verso la FINE del movimento della palpebra e
    in un punto che dipende da quanto e' veloce; la massima pendenza e' il centro del movimento,
    lo stesso punto che nell'EEG da' la massima pendenza del gradino oculare (fronte_eeg).

    Si guarda ogni coppia di frame consecutivi (pendenza del tratto, al suo punto medio) nella
    finestra [t_soglia - prima_s, t_soglia + dopo_s] e si raffina con una parabola sui tratti
    vicini. None se mancano frame (volto perso)."""
    tratti = []   # (punto medio, pendenza * segno)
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
