"""Aligner con meno latenza: stesse garanzie (ogni campione in un solo frame, in ordine,
il video non si blocca mai), ma il frame esce prima.

Differenze rispetto all'Aligner di versione_3:
  1. la finestra EEG del frame e' [t - a*dt, t + (1-a)*dt):
       a = 0   -> come prima: dal frame a quello dopo (bisogna aspettare 1 frame di EEG "futuro")
       a = 0.5 -> centrata sul frame (si aspetta mezzo frame; errore medio 0)
       a = 1   -> dal frame prima fino al frame (non si aspetta EEG futuro; errore medio -dt/2)
     La fine della finestra si calcola col periodo della camera, non col frame successivo:
     non serve piu' avere in coda il frame dopo per consegnare.
     L'inizio e' sempre la fine della finestra precedente: niente buchi ne' doppioni.
  2. "arrivato" appena c'e' l'ultimo campione che cade nella finestra (il prossimo cadrebbe
     gia' fuori), non quando ne arriva uno oltre la fine: fino a 1/256 s in meno.
  3. scadenza opzionale contata dall'arrivo del frame (budget_s): il frame esce comunque entro
     budget_s, segnato incompleto se manca EEG. Cosi' la latenza ha un tetto garantito.
pop_ready() puo' essere chiamato anche a ogni campione EEG (non solo a ogni frame).
"""
from __future__ import annotations

from collections import deque

from .types import EegWindow, InfoFrame, OutputAligned


class AlignerVeloce:
    def __init__(self, offset: float, rate_hz: float, fps: float = 30.0, channels: int = 14,
                 max_wait_s: float = 0.5, a: float = 0.5, budget_s: float | None = None):
        self.offset = offset
        self.rate_hz = rate_hz
        self.channels = channels
        self.max_wait_s = max_wait_s
        self.a = a
        self.budget_s = budget_s
        self._dt = 1.0 / fps          # periodo della camera, aggiornato coi frame veri
        self._frames = deque()        # (InfoFrame, t_arrivo_pc)
        self._eeg = deque()
        self._t_last = float("-inf")
        self._fine_prec = None        # fine della finestra dell'ultimo frame consegnato
        self._t_prec = None           # etichetta dell'ultimo frame entrato
        self._usciti = deque(maxlen=int(10 * fps))   # (id, t0, t1) degli ultimi ~10 s di frame usciti
        # True mentre chi usa l'allineatore gli sta ancora passando EEG arretrato (all'AVVIO, i ~20 s del
        # gesto a blocchi): la scadenza (max_wait_s) si conta dall'orologio del PC, quindi per frame vecchi
        # scadrebbe subito e uscirebbero vuoti. Finche' e' True un frame esce solo quando ha il suo EEG.
        self.sospendi_scadenza = False

    def add_frame(self, frame_id: int, t_video: float, now: float, t_arrivo: float | None = None) -> None:
        t_c = t_video + self.offset
        if self._t_prec is not None:
            d = t_c - self._t_prec
            if 0.5 * self._dt < d < 1.5 * self._dt:      # i salti (frame persi) non contano
                self._dt += 0.02 * (d - self._dt)
        self._t_prec = t_c
        self._frames.append((InfoFrame(frame_id, t_c, now), now if t_arrivo is None else t_arrivo))

    def add_eeg(self, t: float, n: int, values: list[float]) -> None:
        self._eeg.append((t, n, values))
        self._t_last = max(self._t_last, t)

    def _limiti(self, f: InfoFrame) -> tuple[float, float]:
        t1 = f.t_c + (1.0 - self.a) * self._dt
        t0 = f.t_c - self.a * self._dt if self._fine_prec is None else self._fine_prec
        return t0, max(t0, t1)

    def pop_ready(self, now: float) -> list[OutputAligned]:
        out = []
        passo = 1.0 / self.rate_hz
        while self._frames:
            f, t_arr = self._frames[0]
            t0, t1 = self._limiti(f)
            arrivato = self._t_last + passo >= t1 - 1e-6 * passo   # il prossimo campione e' gia' fuori
            scaduto = not self.sospendi_scadenza and now - t1 > self.max_wait_s
            if self.budget_s is not None and now - t_arr >= self.budget_s:
                scaduto = True
            if not (arrivato or scaduto):
                break
            self._frames.popleft()
            self._fine_prec = t1
            out.append(self._deliver(f, t0, t1, arrivato, now))
        return out

    def flush(self, now: float) -> list[OutputAligned]:
        out = self.pop_ready(now)
        while self._frames:
            f, _ = self._frames.popleft()
            t0, t1 = self._limiti(f)
            self._fine_prec = t1
            out.append(self._deliver(f, t0, t1, self._t_last + 1.0 / self.rate_hz >= t1, now))
        return out

    def _deliver(self, f: InfoFrame, t0: float, t1: float, complete: bool, now: float) -> OutputAligned:
        late = []
        while self._eeg and self._eeg[0][0] < t0:     # arrivati tardi: il loro frame e' gia' uscito
            t, n, v = self._eeg.popleft()
            fid = self._di_chi(t)
            if fid is not None:
                late.append((fid, t, n, v))
        self._usciti.append((f.id, t0, t1))
        w = EegWindow(t0, t1, self.channels)
        while self._eeg and self._eeg[0][0] < t1:
            t, n, v = self._eeg.popleft()
            w.t.append(t)
            w.n.append(n)
            w.data.append(v)
        attesi = int((t1 - t0) * self.rate_hz)
        return OutputAligned(f, w, complete and w.size() >= attesi, now, late)

    def _di_chi(self, t: float) -> int | None:
        """Il frame gia' uscito nella cui finestra cade l'etichetta t (None se troppo vecchio)."""
        for fid, t0, t1 in reversed(self._usciti):
            if t0 <= t < t1:
                return fid
            if t1 <= t:
                return None
        return None
