"""L'offset tra video ed EEG, misurato con le 4 chiusure del gesto.

Per ognuna delle chiusure:
  - nel video, l'istante in cui l'EAR scende piu' ripido (fronte_ear): il centro del movimento
    della palpebra;
  - nell'EEG, l'istante in cui il gradino oculare sale piu' ripido (fronte_eeg), cercato in una
    finestra dopo il fronte video (l'EEG arriva in ritardo: Bluetooth, EmotivPRO, LSL).
Il ritardo EEG - video deve essere lo stesso per tutte le chiusure (sono gli stessi ritardi fissi).
L'offset e' la mediana dei ritardi; si accetta solo se sono d'accordo entro max_spread_s.
Meglio rifiutare e far ripetere il gesto che registrare con un offset sbagliato.

Si calcola su tre segnali (frontale = media di AF3 e AF4, AF3, AF4) e si tiene quello in cui i
ritardi sono piu' d'accordo: se un elettrodo ha un cattivo contatto, l'altro salva la calibrazione.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .closure_counter import Closure, fronte_ear
from .eog_closures import CANALI_OCCHI, fronte_eeg, pendenza


@dataclass
class Calibration:
    diffs: list[float] = field(default_factory=list)   # ritardo EEG - video di ogni chiusura [s]
    canale: str = ""                                   # il segnale scelto (frontale, AF3, AF4)
    motivo: str = ""                                   # perche' e' stata rifiutata ("" se accettata)

    @property
    def offset(self) -> float:
        """Offset EEG - video: mediana dei ritardi delle chiusure [s] (0 se non ce ne sono)."""
        if not self.diffs:
            return 0.0
        d = sorted(self.diffs)
        m = len(d) // 2
        return d[m] if len(d) % 2 else (d[m - 1] + d[m]) / 2.0

    @property
    def spread(self) -> float:
        """Quanto i ritardi sono in disaccordo tra loro (massimo - minimo) [s]."""
        return (max(self.diffs) - min(self.diffs)) if self.diffs else float("inf")

    @property
    def ok(self) -> bool:
        return not self.motivo


def calibrate(video: list[Closure], t_ear: list[float], ear: list[float | None],
              t_eeg: list[float], canali: dict[str, list[float]],
              min_offset_s: float = 0.0, max_offset_s: float = 0.6,
              max_spread_s: float = 0.06, min_pendenza: float = 500.0,
              taglio_hz: float = 8.0) -> Calibration:
    """Offset video -> EEG dalle chiusure del gesto.

    video        le chiusure del gesto (dal ClosureCounter, istanti alle soglie);
    t_ear, ear   l'EAR dei frame attorno al gesto (per il fronte a massima pendenza; se mancano
                 si usano gli istanti alle soglie);
    t_eeg, canali  i campioni EEG del tratto, e i segnali tra cui scegliere (canali_occhi()).
    Il fronte EEG si cerca in [fronte_video + min_offset_s, fronte_video + max_offset_s];
    min_pendenza [uV/s] scarta i 'fronti' che sono solo rumore (elettrodo staccato)."""
    cal = Calibration()
    if not video or len(t_eeg) < 3:
        cal.motivo = "niente gesto o niente EEG"
        return cal
    fronti_video = [fronte_ear(t_ear, ear, c.t_close, -1) or c.t_close for c in video]

    candidati = []   # (dispersione, ordine, canale, ritardi)
    for k, nome in enumerate(n for n in CANALI_OCCHI if n in canali):
        d = pendenza(t_eeg, canali[nome], taglio_hz)
        fronti = [fronte_eeg(t_eeg, d, tv + min_offset_s, tv + max_offset_s, +1) for tv in fronti_video]
        if any(f is None or f[1] < min_pendenza for f in fronti):
            continue   # una chiusura senza fronte netto: questo canale non va
        ritardi = [f[0] - tv for f, tv in zip(fronti, fronti_video)]
        candidati.append((max(ritardi) - min(ritardi), k, nome, ritardi))

    if not candidati:
        cal.motivo = "in nessun canale c'e' un fronte netto per tutte le chiusure (contatto AF3/AF4?)"
        return cal
    _, _, cal.canale, cal.diffs = min(candidati, key=lambda c: (c[0], c[1]))
    if cal.spread > max_spread_s:
        cal.motivo = (f"le chiusure non sono d'accordo: dispersione {cal.spread * 1e3:.0f} ms "
                      f"(massimo {max_spread_s * 1e3:.0f})")
    return cal
