"""La "retta dal basso" (inviluppo inferiore).

Problema: abbiamo tanti punti (x, y) dove y = arrivo al PC. Ogni arrivo e' l'istante vero piu'
un ritardo che non e' mai negativo (un dato non arriva prima di essere prodotto). I punti quindi
stanno tutti SOPRA la retta vera, e quelli arrivati piu' in fretta la toccano quasi.
La retta che sta sotto tutti i punti e tocca i piu' bassi e' la stima migliore di quella vera.

Si usa due volte:
  EEG:     x = numero del campione n,  y = istante di arrivo  -> pendenza = periodo dei campioni
  camera:  x = tempo della camera,     y = istante di arrivo  -> pendenza = ritmo della camera

Metodo: contorno convesso inferiore dei punti (algoritmo "monotone chain"), poi si sceglie
il lato del contorno che sta sopra la x media dei punti.
"""
from __future__ import annotations

import math
from collections import deque


def _cross(o, p, q) -> float:
    """Prodotto vettoriale di (o->p) e (o->q): > 0 se i tre punti girano a sinistra."""
    return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])


class LowerEnvelopeFit:
    def __init__(self, window_x: float = 0.0):
        self._window = window_x   # si tengono solo i punti con x negli ultimi window_x (0 = tutti)
        self._pts = deque()       # i punti (x, y), relativi al primo punto ricevuto
        self._has_ref = False
        self._xref = 0.0          # primo punto ricevuto: i conti si fanno relativi a lui,
        self._yref = 0.0          # cosi' i numeri restano piccoli e precisi
        self._slope = 0.0         # pendenza della retta
        self._intercept = 0.0     # intercetta della retta (relativa al primo punto)
        self._valid = False       # True quando c'e' una retta

    def valid(self) -> bool:
        """True se la retta e' stata calcolata."""
        return self._valid

    def slope(self) -> float:
        """Pendenza della retta."""
        return self._slope

    def size(self) -> int:
        """Quanti punti ci sono nella finestra."""
        return len(self._pts)

    def add(self, x: float, y: float) -> None:
        """Aggiunge un punto (x crescenti). Toglie quelli usciti dalla finestra."""
        if not self._has_ref:
            self._xref, self._yref = x, y
            self._has_ref = True
        self._pts.append((x - self._xref, y - self._yref))
        if self._window > 0.0:
            xmin = self._pts[-1][0] - self._window
            while len(self._pts) > 2 and self._pts[0][0] < xmin:
                self._pts.popleft()

    def eval(self, x: float) -> float:
        """La y della retta in x."""
        return self._slope * (x - self._xref) + self._intercept + self._yref

    def inverse(self, y: float) -> float:
        """La x in cui la retta vale y (NaN se non c'e' una retta)."""
        if not self._valid or self._slope == 0.0:
            return math.nan
        return (y - self._yref - self._intercept) / self._slope + self._xref

    def fit(self) -> bool:
        """Ricalcola la retta con i punti attuali. True se ci e' riuscito."""
        if len(self._pts) < 2:
            self._valid = False
            return False

        # 1) contorno inferiore: si scorrono i punti (gia' ordinati per x) e si toglie
        #    ogni punto che resta sopra la linea tra il precedente e il nuovo
        hull = []
        sx = 0.0
        for p in self._pts:
            sx += p[0]
            while len(hull) >= 2 and _cross(hull[-2], hull[-1], p) <= 0.0:
                hull.pop()
            hull.append(p)
        xm = sx / len(self._pts)  # x media dei punti

        # 2) il lato del contorno che sta sopra la x media
        for i in range(len(hull) - 1):
            p, q = hull[i], hull[i + 1]
            if xm <= q[0] or i + 2 == len(hull):
                if q[0] == p[0]:
                    break  # due punti con la stessa x: nessuna retta
                self._slope = (q[1] - p[1]) / (q[0] - p[0])
                self._intercept = p[1] - self._slope * p[0]
                self._valid = True
                return True
        self._valid = False
        return False
