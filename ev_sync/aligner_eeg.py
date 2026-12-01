"""Allineatore guidato dall'EEG: ogni campione EEG, appena arriva, esce subito con il suo frame.

Perche' (consiglio del tutor, 12/11): si allinea il flusso piu' lento (camera, 30 Hz) a quello
piu' veloce (EEG, 256 Hz), e non il contrario. Prima era il frame a guidare: il frame aspettava
TUTTI i suoi campioni EEG e solo allora usciva, con un tetto sull'attesa (oltre il quale usciva
"incompleto"). Ora guida l'EEG:

  - ogni campione EEG, appena arriva, viene abbinato al frame a cui appartiene ed esce subito
    nel flusso dal vivo (pop_campioni): campione per campione, ognuno col suo frame;
  - il frame e' gia' arrivato da tempo, perche' l'EEG di un istante arriva ~150 ms DOPO il video
    dello stesso istante (Bluetooth, EmotivPRO, LSL). Se invece la camera e' rimasta indietro,
    il campione aspetta il suo frame: non si perde e non si abbina a un frame sbagliato;
  - niente tetto: il frame va su file (pop_ready) quando il suo EEG e' finito, cioe' quando arriva
    il primo campione che cade oltre la sua finestra. Se l'EEG si ferma davvero (Bluetooth), il
    frame esce dopo max_wait_s, segnato incompleto, e i campioni che arrivano dopo vanno lo stesso
    nel file, al frame giusto. Nessun dato EEG si perde: meglio aspettare che perdere.

La regola "a quale frame appartiene un campione" e' la stessa di AlignerVeloce (a = 0.5): la
finestra del frame e' centrata sul frame, [fine della finestra precedente, t_frame + dt/2), nel
tempo dell'EEG. Le registrazioni restano quindi identiche nel formato e confrontabili con quelle
gia' fatte. In piu', la fine della finestra di ogni frame si fissa quando il frame entra (con il
periodo della camera di quel momento): cosi' il flusso campione per campione e il file danno
SEMPRE lo stesso frame a ogni campione.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .aligner_veloce import AlignerVeloce
from .types import InfoFrame


@dataclass
class CampioneAllineato:
    """Un'uscita del flusso dal vivo: un campione EEG con il frame a cui appartiene."""
    frame_id: int          # il frame del campione
    t_frame: float         # istante del frame, nel tempo del VIDEO (timestamp camera) [s]
    t: float               # istante del campione, nel tempo dell'EEG [s]
    n: int                 # numero del campione
    values: list           # i 14 canali
    emit_time: float       # quando e' uscito [s, orologio comune]


class AlignerEEG(AlignerVeloce):
    def __init__(self, offset: float, rate_hz: float, fps: float = 30.0, channels: int = 14,
                 max_wait_s: float = 2.0):
        # a = 0.5 (finestra centrata) e nessun tetto: il frame aspetta tutto il suo EEG.
        # max_wait_s vale solo se l'EEG si ferma davvero: e' piu' lungo che in AlignerVeloce (0.5 s).
        super().__init__(offset, rate_hz, fps=fps, channels=channels, max_wait_s=max_wait_s,
                         a=0.5, budget_s=None)
        self._fine = {}            # id frame -> fine della sua finestra, fissata all'ingresso
        self._inizio = {}          # id frame -> inizio, se e' il primo frame (poi conta la fine del precedente)
        self._nuovi = deque()      # campioni non ancora usciti nel flusso: (t, n, valori)
        self._da_t_c = {}          # id frame -> istante del frame nel tempo EEG (per t_frame)
        self.in_attesa_frame = 0   # [diagnosi] quanti campioni hanno dovuto aspettare il loro frame
        self._ultimo_in_attesa = None
        self.senza_frame = 0       # campioni prima del primo frame (non appartengono a nessun frame)

    # ------------------------------------------------------------------ ingressi
    def add_frame(self, frame_id: int, t_video: float, now: float, t_arrivo: float | None = None) -> None:
        super().add_frame(frame_id, t_video, now, t_arrivo)
        f = self._frames[-1][0]
        self._fine[frame_id] = f.t_c + (1.0 - self.a) * self._dt
        self._inizio[frame_id] = f.t_c - self.a * self._dt
        self._da_t_c[frame_id] = f.t_c

    def add_eeg(self, t: float, n: int, values: list[float]) -> None:
        super().add_eeg(t, n, values)
        self._nuovi.append((t, n, values))

    # ------------------------------------------------------------------ finestre
    def _limiti(self, f: InfoFrame) -> tuple[float, float]:
        if self._fine_prec is not None:
            t0 = self._fine_prec
        else:
            t0 = self._inizio.get(f.id, f.t_c - self.a * self._dt)
        t1 = self._fine.get(f.id, f.t_c + (1.0 - self.a) * self._dt)
        return t0, max(t0, t1)

    def _frame_di(self, t: float):
        """Il frame a cui appartiene l'etichetta t: (id, None) se si sa, (None, 'attesa') se il suo
        frame non e' ancora arrivato, (None, 'nessuno') se t e' prima di ogni frame."""
        if self._fine_prec is not None and t < self._fine_prec:
            fid = self._di_chi(t)                    # frame gia' andato su file
            return (fid, None) if fid is not None else (None, "nessuno")
        inizio = self._fine_prec
        for f, _ in self._frames:                    # frame non ancora andati su file, in ordine
            t0 = self._inizio.get(f.id, f.t_c - self.a * self._dt) if inizio is None else inizio
            t1 = max(t0, self._fine.get(f.id, f.t_c + (1.0 - self.a) * self._dt))
            if t < t0:
                return None, "nessuno"               # prima del primo frame
            if t < t1:
                return f.id, None
            inizio = t1
        return None, "attesa"

    # ------------------------------------------------------------------ uscite
    def pop_campioni(self, now: float) -> list[CampioneAllineato]:
        """Il flusso dal vivo: i campioni EEG nuovi, in ordine, ognuno con il suo frame.
        Va chiamata PRIMA di pop_ready(), cosi' i frame che stanno per andare su file sono ancora
        noti. Un campione il cui frame non e' ancora arrivato resta in coda (e con lui quelli dopo,
        per tenere l'ordine) finche' il frame arriva."""
        out = []
        while self._nuovi:
            t, n, v = self._nuovi[0]
            fid, perche = self._frame_di(t)
            if perche == "attesa":
                if n != self._ultimo_in_attesa:      # ogni campione si conta una volta sola
                    self.in_attesa_frame += 1
                    self._ultimo_in_attesa = n
                break
            self._nuovi.popleft()
            if fid is None:
                self.senza_frame += 1
                continue
            t_c = self._da_t_c.get(fid)
            out.append(CampioneAllineato(fid, (t_c - self.offset) if t_c is not None else float("nan"),
                                         t, n, v, now))
        return out

    def pop_ready(self, now: float):
        consegne = super().pop_ready(now)
        self._dimentica(consegne)
        return consegne

    def flush(self, now: float):
        consegne = super().flush(now)
        self._dimentica(consegne)
        return consegne

    def _dimentica(self, consegne) -> None:
        """I frame andati su file non servono piu' per le finestre (restano in _usciti per i ritardatari).
        t_c si tiene ~10 s, per dare t_frame anche ai campioni arrivati tardi."""
        for o in consegne:
            self._fine.pop(o.frame.id, None)
            self._inizio.pop(o.frame.id, None)
        if len(self._da_t_c) > 600:
            for k in sorted(self._da_t_c)[:len(self._da_t_c) - 600]:
                del self._da_t_c[k]
