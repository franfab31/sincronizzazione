"""Lo scostamento tra video ed EEG, misurato con le chiusure del gesto (versione_3, metodo a PENDENZA).

Per ognuna delle 4 chiusure del gesto:
  - nel video, l'istante in cui l'EAR scende piu' ripido (fronte_ear): il centro del movimento
    della palpebra;
  - nell'EEG, l'istante in cui il gradino oculare sale piu' ripido (fronte_eeg), cercato in una
    finestra dopo il fronte video (l'EEG arriva in ritardo: Bluetooth, EmotivPRO, LSL).
Il ritardo EEG - video deve essere lo stesso per tutte e 4 le chiusure (sono gli stessi ritardi
fissi). Lo scostamento e' la mediana dei 4 ritardi; si accetta solo se sono d'accordo entro
max_spread_s. Meglio rifiutare e far ripetere il gesto che registrare con uno scostamento sbagliato.

Si calcola su tre segnali (frontale = media di AF3 e AF4, AF3, AF4) e si tiene quello in cui i 4
ritardi sono piu' d'accordo: se un elettrodo ha un cattivo contatto, l'altro salva la calibrazione.

Solo le CHIUSURE fissano lo scostamento. Le riaperture si misurano lo stesso (dati del 29/10 e
del 02/11: ~50 ms di ritardo in meno e piu' disperse) ma servono solo da informazione.

Perche' non piu' i picchi (versione_2): la mediana mobile cancellava il gradino e lasciava un
picco piccolo in un punto che cambiava ogni volta (ritardi 150-350 ms nello stesso gesto). Sui
dati reali il vecchio metodo accettava 1 tentativo su 14 (02/11) e 5 su 11 (29/10); questo 14/14 e
11/11, con lo stesso scostamento nei due giorni (~130-150 ms con la Orbbec).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .closure_counter import Closure, fronte_ear
from .eog_closures import CANALI_OCCHI, fronte_eeg, pendenza


@dataclass
class Calibration:
    video: list[Closure]                                   # le chiusure del gesto viste dal video
    fronti_video: list[float] = field(default_factory=list)  # istante video di ogni chiusura (max pendenza EAR)
    diffs: list[float] = field(default_factory=list)         # ritardo EEG - video di ogni chiusura [s]
    pendenze: list[float] = field(default_factory=list)      # pendenza EEG di ogni chiusura [uV/s]
    canale: str = ""                                         # il segnale scelto (frontale, AF3, AF4)
    per_canale: dict = field(default_factory=dict)           # per la diagnosi: canale -> ritardi [s] (None = non trovato)
    riaperture: list = field(default_factory=list)           # ritardi delle riaperture [s] (solo informazione)
    motivo: str = ""                                         # perche' e' stata rifiutata ("" se accettata)
    max_spread_s: float = 0.06

    @property
    def offset(self) -> float:
        """Scostamento EEG - video: mediana dei ritardi delle chiusure [s] (0 se non ce ne sono)."""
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
        """Accettata: un fronte EEG per OGNI chiusura del video, d'accordo entro max_spread_s."""
        return (not self.motivo and len(self.video) > 0 and len(self.diffs) == len(self.video)
                and self.spread <= self.max_spread_s)

    @property
    def eeg(self) -> list[Closure]:
        """I fronti EEG delle chiusure, come Closure (t_close = t_open = fronte), per info.json."""
        return [Closure(tv + d, tv + d) for tv, d in zip(self.fronti_video, self.diffs)]


def calibrate(video: list[Closure], t_ear: list[float], ear: list[float | None],
              t_eeg: list[float], canali: dict[str, list[float]],
              min_offset_s: float = 0.0, max_offset_s: float = 0.6,
              max_spread_s: float = 0.06, min_pendenza: float = 500.0,
              taglio_hz: float = 8.0) -> Calibration:
    """Scostamento video -> EEG dalle chiusure del gesto, col metodo a pendenza.

    video   le chiusure del gesto (dal ClosureCounter, istanti alle soglie);
    t_ear, ear   l'EAR dei frame attorno al gesto (per il fronte a massima pendenza; se mancano
            si usano gli istanti alle soglie);
    t_eeg, canali   i campioni EEG del tratto, e i segnali tra cui scegliere (canali_occhi()).
    Il fronte EEG si cerca in [fronte_video + min_offset_s, fronte_video + max_offset_s];
    min_pendenza [uV/s] scarta i 'fronti' che sono solo rumore (elettrodo staccato)."""
    cal = Calibration(video, max_spread_s=max_spread_s)
    if not video or len(t_eeg) < 3:
        cal.motivo = "niente gesto o niente EEG"
        return cal
    cal.fronti_video = [fronte_ear(t_ear, ear, c.t_close, -1) or c.t_close for c in video]

    candidati = []   # (dispersione, ordine, canale, ritardi, pendenze, derivata)
    for k, nome in enumerate(n for n in CANALI_OCCHI if n in canali):
        d = pendenza(t_eeg, canali[nome], taglio_hz)
        fronti = [fronte_eeg(t_eeg, d, tv + min_offset_s, tv + max_offset_s, +1) for tv in cal.fronti_video]
        cal.per_canale[nome] = [None if f is None else f[0] - tv for f, tv in zip(fronti, cal.fronti_video)]
        if any(f is None or f[1] < min_pendenza for f in fronti):
            continue   # una chiusura senza fronte netto: questo canale non va
        ritardi = [f[0] - tv for f, tv in zip(fronti, cal.fronti_video)]
        candidati.append((max(ritardi) - min(ritardi), k, nome, ritardi, [f[1] for f in fronti], d))

    if not candidati:
        cal.motivo = "in nessun canale c'e' un fronte netto per tutte le chiusure (contatto AF3/AF4?)"
        return cal
    _, _, cal.canale, cal.diffs, cal.pendenze, d = min(candidati, key=lambda c: (c[0], c[1]))
    if cal.spread > max_spread_s:
        cal.motivo = (f"le chiusure non sono d'accordo: dispersione {cal.spread * 1e3:.0f} ms "
                      f"(massimo {max_spread_s * 1e3:.0f})")

    # le riaperture, sullo stesso canale: solo informazione
    for c in video:
        tv = fronte_ear(t_ear, ear, c.t_open, +1) or c.t_open
        f = fronte_eeg(t_eeg, d, tv + min_offset_s, tv + max_offset_s, -1)
        cal.riaperture.append(None if f is None else f[0] - tv)
    return cal
