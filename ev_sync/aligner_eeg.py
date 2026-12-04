"""Allineatore: abbina ogni campione EEG al frame video del suo istante.

Ogni frame ha una finestra di EEG centrata sul frame, nel tempo dell'EEG (t_frame + offset):
[fine della finestra del frame precedente, t_frame + dt/2), con dt il periodo della camera.
Le finestre sono una dopo l'altra: ogni campione appartiene a un solo frame, senza buchi ne' doppioni.
La fine della finestra si fissa quando il frame entra, cosi' le due uscite qui sotto danno sempre
lo stesso frame a ogni campione.

Due uscite:
  - pop_campioni(): il flusso dal vivo. Ogni campione EEG, appena arriva, esce con il suo frame.
    Il frame di solito c'e' gia' (l'EEG arriva ~150 ms dopo il video dello stesso istante); se la
    camera e' rimasta indietro, il campione aspetta il suo frame.
  - pop_ready(): i frame completi, da scrivere su file. Un frame e' completo quando e' arrivato
    l'ultimo campione della sua finestra. Se l'EEG si ferma, il frame esce dopo max_wait_s, segnato
    incompleto; i suoi campioni che arrivano dopo escono lo stesso (in `late`) con il frame giusto.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

FINESTRA_PRIMA = 0.5     # la finestra comincia mezzo frame prima del frame e finisce mezzo frame dopo


@dataclass
class InfoFrame:
    """Un frame video come lo vede l'allineatore."""
    id: int          # numero del frame (dalla camera)
    t_c: float       # istante del frame, gia' portato nel tempo dell'EEG [s]


@dataclass
class EegWindow:
    """Il pezzo di EEG che appartiene a un frame: i campioni con etichetta in [t0, t1)."""
    t0: float
    t1: float
    t: list[float] = field(default_factory=list)            # etichetta di ogni campione [s]
    n: list[int] = field(default_factory=list)              # numero di ogni campione
    data: list[list[float]] = field(default_factory=list)   # i 14 canali, una riga per campione

    def size(self) -> int:
        return len(self.t)


@dataclass
class OutputAligned:
    """Un frame completo, con il suo EEG."""
    frame: InfoFrame
    eeg: EegWindow
    complete: bool   # False se manca EEG (arrivato troppo tardi o perso)
    # campioni arrivati dopo che il LORO frame era gia' uscito incompleto: (id_frame, t, n, valori).
    # Il Writer li scrive lo stesso in eeg.csv, con il frame giusto.
    late: list = field(default_factory=list)


@dataclass
class CampioneAllineato:
    """Un'uscita del flusso dal vivo: un campione EEG con il frame a cui appartiene."""
    frame_id: int    # il frame del campione
    t_frame: float   # istante del frame, nel tempo del VIDEO [s]
    t: float         # istante del campione, nel tempo dell'EEG [s]
    n: int           # numero del campione
    values: list     # i 14 canali


class AlignerEEG:
    def __init__(self, offset: float, rate_hz: float, fps: float = 30.0, max_wait_s: float = 2.0):
        self.offset = offset            # EEG = video + offset [s]
        self.rate_hz = rate_hz
        self.max_wait_s = max_wait_s
        # True mentre si passa EEG arretrato (all'AVVIO, i ~20 s del gesto a blocchi): la scadenza si
        # conta dall'orologio del PC, quindi i frame vecchi scadrebbero subito. Finche' e' True un
        # frame esce solo quando ha tutto il suo EEG.
        self.sospendi_scadenza = False
        self._dt = 1.0 / fps            # periodo della camera, aggiornato con i frame veri
        self._t_prec = None             # istante dell'ultimo frame entrato
        self._frames = deque()          # frame non ancora usciti, in ordine
        self._inizio = {}               # id frame -> inizio della finestra (conta solo per il primo frame)
        self._fine = {}                 # id frame -> fine della finestra, fissata all'ingresso
        self._fine_prec = None          # fine della finestra dell'ultimo frame uscito
        self._eeg = deque()             # campioni non ancora usciti su file: (t, n, valori)
        self._nuovi = deque()           # campioni non ancora usciti nel flusso dal vivo
        self._t_last = float("-inf")    # etichetta del campione piu' recente
        self._usciti = deque(maxlen=int(10 * fps))   # (id, t0, t1) dei frame usciti negli ultimi ~10 s
        self._t_c = {}                  # id frame -> t_c, per t_frame dei campioni (ultimi ~600 frame)

    # ------------------------------------------------------------------ ingressi
    def add_frame(self, frame_id: int, t_video: float) -> None:
        t_c = t_video + self.offset
        if self._t_prec is not None:
            d = t_c - self._t_prec
            if 0.5 * self._dt < d < 1.5 * self._dt:      # i salti (frame persi) non contano
                self._dt += 0.02 * (d - self._dt)
        self._t_prec = t_c
        self._frames.append(InfoFrame(frame_id, t_c))
        self._inizio[frame_id] = t_c - FINESTRA_PRIMA * self._dt
        self._fine[frame_id] = t_c + (1.0 - FINESTRA_PRIMA) * self._dt
        self._t_c[frame_id] = t_c
        if len(self._t_c) > 600:
            del self._t_c[next(iter(self._t_c))]

    def add_eeg(self, t: float, n: int, values: list[float]) -> None:
        self._eeg.append((t, n, values))
        self._nuovi.append((t, n, values))
        self._t_last = max(self._t_last, t)

    # ------------------------------------------------------------------ finestre
    def _limiti(self, f: InfoFrame) -> tuple[float, float]:
        t0 = self._inizio[f.id] if self._fine_prec is None else self._fine_prec
        return t0, max(t0, self._fine[f.id])

    def _di_chi(self, t: float) -> int | None:
        """Il frame gia' uscito nella cui finestra cade t (None se troppo vecchio)."""
        for fid, t0, t1 in reversed(self._usciti):
            if t0 <= t < t1:
                return fid
            if t1 <= t:
                return None
        return None

    def _frame_di(self, t: float):
        """Il frame di t: (id, None) se si sa, (None, 'attesa') se il suo frame non e' ancora
        arrivato, (None, 'nessuno') se t e' prima di ogni frame."""
        if self._fine_prec is not None and t < self._fine_prec:
            fid = self._di_chi(t)                    # frame gia' uscito
            return (fid, None) if fid is not None else (None, "nessuno")
        inizio = self._fine_prec
        for f in self._frames:                       # frame non ancora usciti, in ordine
            t0 = self._inizio[f.id] if inizio is None else inizio
            t1 = max(t0, self._fine[f.id])
            if t < t0:
                return None, "nessuno"               # prima del primo frame
            if t < t1:
                return f.id, None
            inizio = t1
        return None, "attesa"

    # ------------------------------------------------------------------ uscite
    def pop_campioni(self) -> list[CampioneAllineato]:
        """Il flusso dal vivo: i campioni nuovi, in ordine, ognuno con il suo frame. Va chiamata
        PRIMA di pop_ready(). Un campione il cui frame non e' ancora arrivato resta in coda (e con
        lui quelli dopo, per tenere l'ordine)."""
        out = []
        while self._nuovi:
            t, n, v = self._nuovi[0]
            fid, perche = self._frame_di(t)
            if perche == "attesa":
                break
            self._nuovi.popleft()
            if fid is None:
                continue                             # prima del primo frame: di nessuno
            t_c = self._t_c.get(fid)
            t_frame = t_c - self.offset if t_c is not None else float("nan")
            out.append(CampioneAllineato(fid, t_frame, t, n, v))
        return out

    def pop_ready(self, now: float) -> list[OutputAligned]:
        """I frame completi (o scaduti), in ordine."""
        out = []
        passo = 1.0 / self.rate_hz
        while self._frames:
            t0, t1 = self._limiti(self._frames[0])
            arrivato = self._t_last + passo >= t1 - 1e-6 * passo   # il prossimo campione e' gia' fuori
            scaduto = not self.sospendi_scadenza and now - t1 > self.max_wait_s
            if not (arrivato or scaduto):
                break
            out.append(self._esce(t0, t1, arrivato))
        return out

    def flush(self) -> list[OutputAligned]:
        """Alla fine: fa uscire tutti i frame rimasti."""
        out = []
        passo = 1.0 / self.rate_hz
        while self._frames:
            t0, t1 = self._limiti(self._frames[0])
            out.append(self._esce(t0, t1, self._t_last + passo >= t1 - 1e-6 * passo))
        return out

    def _esce(self, t0: float, t1: float, arrivato: bool) -> OutputAligned:
        f = self._frames.popleft()
        self._fine_prec = t1
        self._inizio.pop(f.id, None)
        self._fine.pop(f.id, None)
        late = []
        while self._eeg and self._eeg[0][0] < t0:     # arrivati tardi: il loro frame e' gia' uscito
            t, n, v = self._eeg.popleft()
            fid = self._di_chi(t)
            if fid is not None:
                late.append((fid, t, n, v))
        self._usciti.append((f.id, t0, t1))
        w = EegWindow(t0, t1)
        while self._eeg and self._eeg[0][0] < t1:
            t, n, v = self._eeg.popleft()
            w.t.append(t)
            w.n.append(n)
            w.data.append(v)
        attesi = int((t1 - t0) * self.rate_hz)
        return OutputAligned(f, w, arrivato and w.size() >= attesi, late)
