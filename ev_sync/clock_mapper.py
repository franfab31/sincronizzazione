"""Video: dal tempo della camera all'orologio comune del PC.

Per ogni frame conosciamo il tempo secondo la camera (t_camera) e l'istante di arrivo:
    arrivo = t_camera + differenza tra i due orologi + ritardo,   con ritardo >= 0.
La retta dal basso su (t_camera, arrivo) toglie il ritardo variabile e segue la deriva
(la camera non va esattamente alla velocita' dichiarata).

Protezione (10/11): la retta dal basso funziona solo se ogni tanto un frame arriva "in fretta".
Se invece i frame restano in coda in modo stabile (il programma non sta dietro alla camera), TUTTI
gli arrivi sono in ritardo e la retta, da sola, piano piano salirebbe fino a loro: le etichette dei
frame slitterebbero di centinaia di ms (successo il 09/11: +300 ms dopo ~20 s di coda).
Per questo si guarda di quanto ogni frame arriva sopra la retta: se nell'ultimo secondo nemmeno un
frame e' arrivato entro hold_s dalla retta, c'e' una coda. Finche' dura, la retta resta quella di
prima e i frame in coda non entrano nel calcolo (non dicono niente sull'orologio).
held() conta per quanti frame e' successo, holding() dice se sta succedendo adesso.
"""
from __future__ import annotations

from collections import deque

from .lower_envelope import LowerEnvelopeFit


class ClockMapper:
    def __init__(self, window_s: float = 60.0, settle_s: float = 5.0, hold_s: float = 0.025,
                 recent: int = 30):
        self._fit = LowerEnvelopeFit(window_s)
        self._has_first = False
        self._first_offset = 0.0  # arrivo - t_camera del primo frame, finche' non c'e' la retta
        self._settle_s = settle_s   # prima di questi secondi di dati la protezione non scatta
        self._hold_s = hold_s       # ritardo sopra la retta oltre cui un frame e' "in coda" [s]
        self._recent = deque(maxlen=recent)   # ritardo sopra la retta degli ultimi frame (~1 s)
        self._t_first = 0.0
        self._line = None           # la retta in uso: (pendenza, x di appoggio, y di appoggio)
        self._held = 0
        self._holding = False

    def observe(self, t_camera: float, arrival: float) -> None:
        """Un frame: tempo della camera e istante di arrivo."""
        if not self._has_first:
            self._first_offset = arrival - t_camera
            self._t_first = t_camera
            self._has_first = True
        if self._line is not None and t_camera - self._t_first >= self._settle_s:
            self._recent.append(arrival - self._eval(t_camera))
            if len(self._recent) == self._recent.maxlen and min(self._recent) > self._hold_s:
                self._held += 1      # coda stabile: la retta resta quella di prima
                self._holding = True
                return
            if self._recent[-1] > self._hold_s:
                return               # frame in ritardo: non serve alla retta dal basso, non entra
        self._holding = False
        self._fit.add(t_camera, arrival)
        if self._fit.fit():
            self._line = (self._fit.slope(), t_camera, self._fit.eval(t_camera))

    def _eval(self, t_camera: float) -> float:
        slope, x0, y0 = self._line
        return y0 + slope * (t_camera - x0)

    def map(self, t_camera: float) -> float:
        """Tempo della camera -> orologio comune (l'etichetta del frame)."""
        if self._line is not None:
            return self._eval(t_camera)
        return t_camera + self._first_offset

    def valid(self) -> bool:
        return self._line is not None

    def held(self) -> int:
        """Per quanti frame la retta e' rimasta ferma perche' i frame erano in coda."""
        return self._held

    def holding(self) -> bool:
        """True se adesso i frame sono in coda (la retta e' ferma)."""
        return self._holding

    def drift_ppm(self) -> float:
        """Quanto la camera e' piu' veloce (+) o piu' lenta (-) del PC, in parti per milione."""
        if self._line is None or self._line[0] <= 0.0:
            return 0.0
        return (1.0 / self._line[0] - 1.0) * 1e6
