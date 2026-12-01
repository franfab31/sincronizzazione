"""Il pannello che si vede sotto il video durante la REGISTRAZIONE: occhi (dal video) ed EEG sullo
stesso asse dei tempi, gia' allineati con lo scostamento della calibrazione.

  riga in alto   EAR del video (verde): scende quando gli occhi si chiudono;
  riga in basso  il canale degli occhi scelto in calibrazione (frontale, AF3 o AF4): sale di
                 ~300-400 uV quando gli occhi si chiudono.

Se la sincronizzazione e' buona, la discesa dell'EAR e il gradino dell'EEG cadono nello stesso punto
(stessa x). La linea bianca a destra e' "adesso" (il frame che si vede sopra). L'EEG si ferma un po'
prima: e' il ritardo con cui arriva al PC (~150 ms), la zona grigia "in arrivo".

Con sinc=True lo stesso pannello accompagna il frame consegnato dall'Aligner (finestra "sincronizzato"
di registra.py): video ed EEG insieme, in ritardo di ~150-180 ms sulla diretta.

Il pannello e' solo per lo schermo: le immagini salvate in video.mp4 non lo contengono.
"""
from __future__ import annotations

import cv2
import numpy as np

from .types import EPOC_CHANNELS

_I_AF3, _I_AF4 = EPOC_CHANNELS.index("AF3"), EPOC_CHANNELS.index("AF4")

SFONDO = (25, 25, 25)
GRIGLIA = (70, 70, 70)
TESTO = (200, 200, 200)
COL_EAR = (80, 220, 80)      # verde (BGR)
COL_EEG = (60, 170, 255)     # arancio (BGR)
COL_ADESSO = (255, 255, 255)


class _Anello:
    """Buffer circolare di coppie (tempo, valore) in array numpy: aggiungere costa poco e leggere
    gli ultimi valori non richiede di convertire liste di tuple a ogni frame."""

    def __init__(self, capacita: int):
        self.t = np.zeros(capacita)
        self.v = np.zeros(capacita)
        self.cap, self.pos, self.n = capacita, 0, 0

    def append(self, t: float, v: float) -> None:
        self.t[self.pos] = t
        self.v[self.pos] = v
        self.pos = (self.pos + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def ultimo_t(self) -> float | None:
        return None if self.n == 0 else float(self.t[self.pos - 1])

    def dati(self) -> tuple[np.ndarray, np.ndarray]:
        """Tutti i valori in ordine, dal piu' vecchio al piu' nuovo."""
        if self.n < self.cap:
            return self.t[:self.n], self.v[:self.n]
        return np.concatenate([self.t[self.pos:], self.t[:self.pos]]), np.concatenate([self.v[self.pos:], self.v[:self.pos]])


class VistaLive:
    def __init__(self, offset: float, canale: str = "AF3", finestra_s: float = 5.0, altezza: int = 230,
                 scala_uv: float = 800.0, rate_hz: float = 256.0, fps: float = 30.0):
        self.offset = offset            # EEG = video + offset [s]
        self.canale = canale            # "frontale", "AF3" o "AF4"
        self.finestra_s = finestra_s    # quanti secondi si vedono
        self.altezza = altezza          # altezza del pannello [pixel]
        self.scala_uv = scala_uv        # quanti uV copre la riga dell'EEG (dal basso all'alto)
        self.rate_hz = rate_hz
        self._ear = _Anello(int((finestra_s + 1) * fps * 1.5))
        self._eeg = _Anello(int((finestra_s + 1) * rate_hz * 1.2))

    # ------------------------------------------------------------- i dati
    def add_ear(self, t_video: float, ear: float | None) -> None:
        """L'EAR di un frame (None se il volto non e' stato trovato), con l'etichetta del frame."""
        self._ear.append(t_video, np.nan if ear is None else ear)

    def add_eeg(self, t_eeg: float, valori: list[float]) -> None:
        """Un campione EEG (14 canali) con la sua etichetta: passa nel tempo del video."""
        if self.canale == "AF4":
            v = valori[_I_AF4]
        elif self.canale == "frontale":
            v = (valori[_I_AF3] + valori[_I_AF4]) / 2.0
        else:
            v = valori[_I_AF3]
        self._eeg.append(t_eeg - self.offset, v)

    # ------------------------------------------------------------- il disegno
    def pannello(self, larghezza: int, t_adesso: float, sinc: bool = False) -> np.ndarray:
        """L'immagine del pannello (altezza x larghezza), con 'adesso' = etichetta del frame mostrato.
        sinc=False: il frame e' quello in diretta, l'EEG si ferma prima (zona grigia "in arrivo").
        sinc=True:  il frame e' quello consegnato dall'Aligner (in ritardo), quindi il suo EEG c'e'
                    fino ad 'adesso'; i dati piu' recenti di 'adesso' non si disegnano."""
        h, w = self.altezza, larghezza
        if getattr(self, "_sfondo", None) is None or self._sfondo.shape[:2] != (h, w):
            self._sfondo = np.full((h, w, 3), SFONDO, dtype=np.uint8)   # costa: si fa una volta sola
        img = self._sfondo.copy()
        sx, dx = 8, 70                          # margini: a destra lo spazio per le scritte
        x_adesso = w - dx
        t_da = t_adesso - self.finestra_s

        def x_di(t):
            return sx + (np.asarray(t) - t_da) / self.finestra_s * (x_adesso - sx)

        # le due righe: EAR in alto, EEG in basso
        r_ear = (22, 22 + int(0.30 * (h - 30)))
        r_eeg = (r_ear[1] + 14, h - 8)

        # griglia: una linea al secondo, con l'etichetta
        for k in range(int(self.finestra_s) + 1):
            x = int(x_di(t_adesso - k))
            cv2.line(img, (x, 16), (x, h - 4), GRIGLIA, 1)
            if k:
                cv2.putText(img, f"-{k} s", (x + 3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TESTO, 1)

        # EEG: zona grigia tra l'ultimo campione arrivato (fino ad adesso) e adesso
        te_tutti, ve_tutti = self._eeg.dati()
        prima = te_tutti[te_tutti <= t_adesso]
        ultimo_eeg = float(prima[-1]) if len(prima) else None
        if ultimo_eeg is not None and ultimo_eeg < t_adesso - 2.0 / self.rate_hz:
            x0 = int(max(sx, x_di(ultimo_eeg)))
            cv2.rectangle(img, (x0, r_eeg[0]), (x_adesso, r_eeg[1]), (45, 45, 45), -1)

        # EAR
        t, e = self._ear.dati()
        sel = (t >= t_da) & (t <= t_adesso)
        t, e = t[sel], e[sel]
        if len(t):
            y = r_ear[1] - np.clip(e / 0.40, 0, 1) * (r_ear[1] - r_ear[0])
            self._linea(img, t, x_di(t), y, COL_EAR, salto=0.2)

        # EEG: centrato sulla mediana di quello che si vede, leggermente lisciato
        sel = (te_tutti >= t_da) & (te_tutti <= t_adesso)
        t, v = te_tutti[sel], ve_tutti[sel]
        if len(t) > 4:
            k = 5                                    # ~20 ms a 256 Hz
            v = np.convolve(np.pad(v, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
            centro = np.median(v)
            meta = (r_eeg[1] - r_eeg[0]) / 2
            ymid = (r_eeg[0] + r_eeg[1]) / 2
            y = ymid - np.clip((v - centro) / (self.scala_uv / 2), -1, 1) * meta
            self._linea(img, t, x_di(t), y, COL_EEG, salto=3.0 / self.rate_hz)

        # adesso
        cv2.line(img, (x_adesso, 16), (x_adesso, h - 4), COL_ADESSO, 1)
        cv2.putText(img, "adesso", (x_adesso + 4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL_ADESSO, 1)

        # scritte
        cv2.putText(img, "EAR (video)", (x_adesso + 4, r_ear[0] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL_EAR, 1)
        cv2.putText(img, f"{self.canale} (EEG)", (x_adesso + 4, r_eeg[0] + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL_EEG, 1)
        cv2.putText(img, f"{self.scala_uv:.0f} uV", (x_adesso + 4, r_eeg[0] + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TESTO, 1)
        if sinc and ultimo_eeg is not None:
            manca = (t_adesso - ultimo_eeg) * 1e3
            if manca < 2e3 / self.rate_hz + 1:
                cv2.putText(img, "completo", (x_adesso + 4, r_eeg[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL_EAR, 1)
            else:
                cv2.putText(img, "manca", (x_adesso + 4, r_eeg[1] - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.35, TESTO, 1)
                cv2.putText(img, f"{manca:.0f} ms", (x_adesso + 4, r_eeg[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                            (80, 80, 255), 1)
        elif ultimo_eeg is not None:
            rit = (t_adesso - ultimo_eeg) * 1e3
            cv2.putText(img, "arriva", (x_adesso + 4, r_eeg[1] - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.35, TESTO, 1)
            cv2.putText(img, f"+{rit:.0f} ms", (x_adesso + 4, r_eeg[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        TESTO if rit < 300 else (80, 80, 255), 1)
        else:
            cv2.putText(img, "in attesa", (x_adesso + 4, r_eeg[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, TESTO, 1)
        return img

    @staticmethod
    def _linea(img, t, x, y, colore, salto: float) -> None:
        """Una spezzata; si interrompe dove mancano dati (NaN, o due punti distanti piu' di 'salto' s)."""
        t = np.asarray(t, dtype=float)
        ok = np.isfinite(y)
        if ok.sum() < 2:
            return
        nuovo = np.ones(len(t), dtype=bool)               # dove comincia un pezzo nuovo
        nuovo[1:] = ~ok[:-1] | (np.diff(t) > salto)
        punti = np.stack([np.round(x), np.where(ok, np.round(y), 0)], axis=1).astype(np.int32)
        pezzi = []
        for idx in np.split(np.arange(len(t)), np.flatnonzero(nuovo)[1:]):
            idx = idx[ok[idx]]
            if len(idx) > 1:
                pezzi.append(punti[idx])
        if pezzi:
            cv2.polylines(img, pezzi, False, colore, 1, cv2.LINE_AA)
