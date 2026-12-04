"""I bip che guidano il gesto e i controlli (si sentono anche a occhi chiusi).

Il bip suona su tutte le uscite audio insieme (altoparlanti e cuffie, anche Bluetooth).
Le cuffie Bluetooth, quando non ricevono audio, si "addormentano" e impiegano 0,2-0,5 s a ripartire,
quindi un bip breve andrebbe perso: per questo su ogni uscita resta aperto per tutta la sessione un
flusso muto (avvia_audio()) in cui i bip vengono mescolati. Le uscite "Hands-Free" (le cuffie in
modo chiamata) si saltano: aprirle puo' spegnere l'audio normale. Le cuffie vanno collegate prima
di avviare. Se sounddevice non va, si usa il bip di sistema.
"""
from __future__ import annotations

import threading

import numpy as np

AMPIEZZA = 0.37
CHIAMATA = ("hands-free", "hands free", "handsfree")

_flussi = None          # i flussi sempre aperti, uno per uscita (None = non ancora avviati)
_blocco = threading.Lock()


def _uscite(sd) -> list[dict]:
    """Le uscite audio del PC, tranne quelle Hands-Free. Su Windows solo quelle WASAPI, una per
    dispositivo vero (MME e DirectSound ripetono gli stessi dispositivi)."""
    wasapi = [k for k, a in enumerate(sd.query_hostapis()) if "WASAPI" in a["name"]]
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] <= 0 or (wasapi and d["hostapi"] not in wasapi):
            continue
        if any(c in d["name"].lower() for c in CHIAMATA):
            continue
        out.append({"indice": i, "nome": d["name"], "canali": min(2, d["max_output_channels"]),
                    "rate": int(d["default_samplerate"])})
    return out


def _onda(freq: float, ms: float, rate: int, canali: int) -> np.ndarray:
    n = int(rate * ms / 1000)
    x = (AMPIEZZA * np.sin(2 * np.pi * freq * np.arange(n) / rate)).astype("float32")
    k = min(n, int(rate * 0.005))                  # 5 ms di attacco e coda: niente "clic"
    if k > 0:
        rampa = np.linspace(0.0, 1.0, k, dtype="float32")
        x[:k] *= rampa
        x[-k:] *= rampa[::-1]
    return np.repeat(x[:, None], canali, axis=1)


class _FlussoSempreAperto:
    """Un flusso audio che suona silenzio; i bip vengono mescolati dentro."""

    def __init__(self, sd, u: dict):
        self.u = u
        self._attesa = []          # suoni ancora da suonare, in ordine
        self._pos = 0              # quanto del primo e' gia' stato suonato
        self._lock = threading.Lock()
        self.stream = sd.OutputStream(device=u["indice"], samplerate=u["rate"], channels=u["canali"],
                                      dtype="float32", callback=self._callback)
        self.stream.start()

    def _callback(self, outdata, frames, tempo, stato) -> None:
        outdata.fill(0)
        with self._lock:
            fatti = 0
            while fatti < frames and self._attesa:
                pezzo = self._attesa[0]
                n = min(frames - fatti, len(pezzo) - self._pos)
                outdata[fatti:fatti + n] = pezzo[self._pos:self._pos + n]
                fatti += n
                self._pos += n
                if self._pos >= len(pezzo):
                    self._attesa.pop(0)
                    self._pos = 0

    def suona(self, freq: float, ms: float) -> None:
        dati = _onda(freq, ms, self.u["rate"], self.u["canali"])
        with self._lock:
            self._attesa.append(dati)

    def attivo(self) -> bool:
        try:
            return bool(self.stream.active)
        except Exception:
            return False

    def chiudi(self) -> None:
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass


def avvia_audio() -> None:
    """Apre i flussi sempre aperti (all'avvio, cosi' le cuffie sono gia' sveglie al primo bip)."""
    global _flussi
    with _blocco:
        if _flussi is not None:
            return
        _flussi = []
        try:
            import sounddevice as sd
            uscite = _uscite(sd)
        except Exception:
            return
        for u in uscite:
            try:
                _flussi.append(_FlussoSempreAperto(sd, u))
            except Exception as e:
                print(f"  audio: non riesco ad aprire '{u['nome']}' ({e})")


def ferma_audio() -> None:
    global _flussi
    with _blocco:
        for f in _flussi or []:
            f.chiudi()
        _flussi = None


def _bip_di_sistema(freq: float, ms: float) -> None:
    def lavoro() -> None:
        try:
            import winsound
            winsound.Beep(int(max(37, min(32767, freq))), int(ms))
        except Exception:
            print("\a", end="", flush=True)
    threading.Thread(target=lavoro, daemon=True).start()


def bip(freq: float = 1200, ms: float = 150) -> None:
    """Suona un bip senza fermare il programma, su tutte le uscite aperte."""
    if _flussi is None:
        avvia_audio()
    vivi = [f for f in (_flussi or []) if f.attivo()]
    if not vivi:
        _bip_di_sistema(freq, ms)
        return
    for f in vivi:
        f.suona(freq, ms)
