from __future__ import annotations

from dataclasses import dataclass, field

from .closure_counter import Closure, fronte_ear
from .eog_closures import CANALI_OCCHI, fronte_eeg, pendenza


@dataclass
class Calibration:
    video: list[Closure]
    fronti_video: list[float] = field(default_factory=list)
    diffs: list[float] = field(default_factory=list)
    pendenze: list[float] = field(default_factory=list)
    canale: str = ""
    per_canale: dict = field(default_factory=dict)
    riaperture: list = field(default_factory=list)
    motivo: str = ""
    max_spread_s: float = 0.06

    @property
    def offset(self) -> float:
        if not self.diffs:
            return 0.0
        d = sorted(self.diffs)
        m = len(d) // 2
        return d[m] if len(d) % 2 else (d[m - 1] + d[m]) / 2.0

    @property
    def spread(self) -> float:
        return (max(self.diffs) - min(self.diffs)) if self.diffs else float("inf")

    @property
    def ok(self) -> bool:
        return (not self.motivo and len(self.video) > 0 and len(self.diffs) == len(self.video)
                and self.spread <= self.max_spread_s)

    @property
    def eeg(self) -> list[Closure]:
        return [Closure(tv + d, tv + d) for tv, d in zip(self.fronti_video, self.diffs)]


def calibrate(video: list[Closure], t_ear: list[float], ear: list[float | None],
              t_eeg: list[float], canali: dict[str, list[float]],
              min_offset_s: float = 0.0, max_offset_s: float = 0.6,
              max_spread_s: float = 0.06, min_pendenza: float = 500.0,
              taglio_hz: float = 8.0) -> Calibration:
    cal = Calibration(video, max_spread_s=max_spread_s)
    if not video or len(t_eeg) < 3:
        cal.motivo = "niente gesto o niente EEG"
        return cal
    cal.fronti_video = [fronte_ear(t_ear, ear, c.t_close, -1) or c.t_close for c in video]

    candidati = []
    for k, nome in enumerate(n for n in CANALI_OCCHI if n in canali):
        d = pendenza(t_eeg, canali[nome], taglio_hz)
        fronti = [fronte_eeg(t_eeg, d, tv + min_offset_s, tv + max_offset_s, +1) for tv in cal.fronti_video]
        cal.per_canale[nome] = [None if f is None else f[0] - tv for f, tv in zip(fronti, cal.fronti_video)]
        if any(f is None or f[1] < min_pendenza for f in fronti):
            continue
        ritardi = [f[0] - tv for f, tv in zip(fronti, cal.fronti_video)]
        candidati.append((max(ritardi) - min(ritardi), k, nome, ritardi, [f[1] for f in fronti], d))

    if not candidati:
        cal.motivo = "in nessun canale c'e' un fronte netto per tutte le chiusure (contatto AF3/AF4?)"
        return cal
    _, _, cal.canale, cal.diffs, cal.pendenze, d = min(candidati, key=lambda c: (c[0], c[1]))
    if cal.spread > max_spread_s:
        cal.motivo = (f"le chiusure non sono d'accordo: dispersione {cal.spread * 1e3:.0f} ms "
                      f"(massimo {max_spread_s * 1e3:.0f})")


    for c in video:
        tv = fronte_ear(t_ear, ear, c.t_open, +1) or c.t_open
        f = fronte_eeg(t_eeg, d, tv + min_offset_s, tv + max_offset_s, -1)
        cal.riaperture.append(None if f is None else f[0] - tv)
    return cal
