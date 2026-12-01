"""I bip che guidano il gesto (si sentono anche a occhi chiusi).

Versione 4: il bip suona su TUTTE le uscite audio insieme (altoparlanti del PC e cuffie, anche
Bluetooth), non solo su quella predefinita di Windows. Serve sounddevice (si installa con
mediapipe); se manca o non va, si torna al bip di prima, solo sull'uscita predefinita.

Cuffie Bluetooth: quando non ricevono audio si "addormentano" e impiegano 0,2-0,5 s a ripartire,
quindi un bip breve andava perso. Per questo su ogni uscita resta aperto per tutta la sessione un
flusso audio muto (avvia_audio()), in cui i bip vengono mescolati: le cuffie restano sveglie e il
bip arriva intero. Le uscite "Hands-Free" (il microfono delle cuffie, modo chiamata) si saltano:
aprirle fa passare le cuffie in modo chiamata e puo' spegnere l'audio normale.

Quali uscite: imposta_uscite("tutte") (default), imposta_uscite("predefinita") (come prima), oppure
un elenco di pezzi di nome separati da virgola, es. imposta_uscite("altoparlanti,cuffie").
Lo stesso si puo' dare con la variabile d'ambiente EV_SYNC_AUDIO.
Le uscite si cercano all'avvio: le cuffie vanno collegate PRIMA di avviare.
"""
from __future__ import annotations

import io
import math
import os
import struct
import threading
import tempfile
import wave

AMPIEZZA = 12000 / 32767          # stesso volume del bip di prima
CHIAMATA = ("hands-free", "hands free", "handsfree")   # uscite "modo chiamata" delle cuffie BT

_scelta = os.environ.get("EV_SYNC_AUDIO", "tutte")
_uscite = None                    # elenco scelto (None = non ancora cercato)
_flussi = None                    # i flussi sempre aperti, uno per uscita (None = non ancora avviati)
_blocco = threading.Lock()


def tono(freq: float, ms: float, rate: int = 22050) -> bytes:
    """Un tono (onda sinusoidale) di freq Hz e ms millisecondi, come file WAV in memoria."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        n = int(rate * ms / 1000)
        w.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / rate)))
                               for i in range(n)))
    return buf.getvalue()


# ---------------------------------------------------------------------- quali uscite
def uscite_audio(sd) -> list[dict]:
    """Le uscite audio del PC: {indice, nome, canali, rate, chiamata}. Su Windows solo quelle
    WASAPI, che sono una per dispositivo vero (MME e DirectSound ripetono gli stessi dispositivi)."""
    apis = sd.query_hostapis()
    wasapi = [k for k, a in enumerate(apis) if "WASAPI" in a["name"]]
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] <= 0:
            continue
        if wasapi and d["hostapi"] not in wasapi:
            continue
        out.append({"indice": i, "nome": d["name"], "canali": min(2, d["max_output_channels"]),
                    "rate": int(d["default_samplerate"]),
                    "chiamata": any(c in d["name"].lower() for c in CHIAMATA)})
    return out


def scegli_uscite(elenco: list[dict], scelta: str) -> list[dict]:
    """"tutte" -> tutte tranne quelle Hands-Free; "predefinita" -> nessuna (si usa il bip di
    Windows); altrimenti quelle il cui nome contiene uno dei pezzi separati da virgola (maiuscole
    indifferenti; cosi' una Hands-Free si puo' scegliere apposta)."""
    scelta = (scelta or "tutte").strip().lower()
    if scelta == "predefinita":
        return []
    if scelta == "tutte":
        return [u for u in elenco if not u.get("chiamata")]
    pezzi = [p.strip() for p in scelta.split(",") if p.strip()]
    return [u for u in elenco if any(p in u["nome"].lower() for p in pezzi)]


def imposta_uscite(scelta: str) -> None:
    """Cambia le uscite da usare. Va chiamata prima di avvia_audio()/del primo bip."""
    global _scelta, _uscite
    ferma_audio()
    with _blocco:
        _scelta = scelta
        _uscite = None


def _carica_uscite() -> list[dict]:
    global _uscite
    with _blocco:
        if _uscite is None:
            try:
                import sounddevice as sd
                _uscite = scegli_uscite(uscite_audio(sd), _scelta)
            except Exception:
                _uscite = []
        return _uscite


def descrivi_uscite() -> str:
    """Una riga per uscita, con [x] su quelle che suoneranno (per stamparle all'avvio)."""
    try:
        import sounddevice as sd
        tutte = uscite_audio(sd)
    except Exception as e:
        return f"  (sounddevice non disponibile: {e}; il bip va solo sull'uscita predefinita)"
    scelte = {u["indice"] for u in _carica_uscite()}
    if not tutte:
        return "  (nessuna uscita audio trovata)"
    righe = []
    for u in tutte:
        nota = "   <- modo chiamata, saltata" if u["chiamata"] and u["indice"] not in scelte else ""
        righe.append(f"  [{'x' if u['indice'] in scelte else ' '}] {u['nome']}{nota}")
    if not scelte:
        righe.append("  nessuna scelta: il bip va solo sull'uscita predefinita di Windows")
    return "\n".join(righe)


# ---------------------------------------------------------------------- i suoni
def _onda(freq: float, ms: float, rate: int, canali: int):
    import numpy as np
    n = int(rate * ms / 1000)
    x = (AMPIEZZA * np.sin(2 * np.pi * freq * np.arange(n) / rate)).astype("float32")
    k = min(n, int(rate * 0.005))                  # 5 ms di attacco e coda: niente "clic"
    if k > 0:
        rampa = np.linspace(0.0, 1.0, k, dtype="float32")
        x[:k] *= rampa
        x[-k:] *= rampa[::-1]
    return np.repeat(x[:, None], canali, axis=1)


class FlussoSempreAperto:
    """Un flusso audio che resta aperto e suona silenzio; i bip vengono mescolati dentro.
    La callback gira nel thread audio: copia dal buffer e basta."""

    def __init__(self, sd, u: dict):
        import numpy as np
        self.np = np
        self.u = u
        self._attesa = []          # array (n, canali) ancora da suonare, in ordine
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


def avvia_audio() -> list[str]:
    """Apre i flussi sempre aperti sulle uscite scelte (da chiamare all'avvio, cosi' le cuffie
    Bluetooth sono gia' sveglie al primo bip). Restituisce i nomi delle uscite aperte."""
    global _flussi
    uscite = _carica_uscite()
    with _blocco:
        if _flussi is not None:
            return [f.u["nome"] for f in _flussi]
        _flussi = []
        try:
            import sounddevice as sd
        except Exception:
            return []
        for u in uscite:
            try:
                _flussi.append(FlussoSempreAperto(sd, u))
            except Exception as e:
                print(f"  audio: non riesco ad aprire '{u['nome']}' ({e})")
        return [f.u["nome"] for f in _flussi]


def ferma_audio() -> None:
    global _flussi
    with _blocco:
        for f in _flussi or []:
            f.chiudi()
        _flussi = None


def _suona_wav(freq: float, ms: float) -> None:
    """Riproduce il tono come file WAV sull'uscita predefinita (il bip di prima)."""
    import winsound
    nome = os.path.join(tempfile.gettempdir(), f"ev_sync_bip_{freq:g}_{ms:g}.wav")
    if not os.path.exists(nome):
        with open(nome, "wb") as fh:
            fh.write(tono(freq, ms))
    winsound.PlaySound(nome, winsound.SND_FILENAME)   # sincrono: gira nel thread qui sotto


def _bip_predefinito(freq: float, ms: float) -> None:
    try:
        import winsound  # noqa: F401
    except ImportError:
        print("\a", end="", flush=True)
        return

    def lavoro() -> None:
        try:
            _suona_wav(freq, ms)
        except Exception:
            try:
                import winsound
                winsound.Beep(int(max(37, min(32767, freq))), int(ms))   # ripiego: bip di sistema
            except Exception:
                print("\a", end="", flush=True)

    threading.Thread(target=lavoro, daemon=True).start()


def bip(freq: float = 1200, ms: float = 150, solo: str | None = None) -> None:
    """Suona un bip senza fermare il programma, su tutte le uscite aperte insieme (o solo su quella
    il cui nome contiene `solo`). Se nessun flusso e' aperto, sull'uscita predefinita come prima."""
    if _flussi is None:
        avvia_audio()
    vivi = [f for f in (_flussi or []) if f.attivo()]
    if solo is not None:
        vivi = [f for f in vivi if solo.lower() in f.u["nome"].lower()]
    if not vivi:
        _bip_predefinito(freq, ms)
        return
    for f in vivi:
        f.suona(freq, ms)
