from __future__ import annotations

import io
import math
import os
import struct
import threading
import tempfile
import wave


def tono(freq: float, ms: float, rate: int = 22050) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        n = int(rate * ms / 1000)
        w.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / rate)))
                               for i in range(n)))
    return buf.getvalue()


def _suona_wav(freq: float, ms: float) -> None:
    import winsound
    nome = os.path.join(tempfile.gettempdir(), f"ev_sync_bip_{freq:g}_{ms:g}.wav")
    if not os.path.exists(nome):
        with open(nome, "wb") as fh:
            fh.write(tono(freq, ms))
    winsound.PlaySound(nome, winsound.SND_FILENAME)


def bip(freq: float = 1200, ms: float = 150) -> None:
    try:
        import winsound
    except ImportError:
        print("\a", end="", flush=True)
        return

    def lavoro() -> None:
        try:
            _suona_wav(freq, ms)
        except Exception:
            try:
                import winsound
                winsound.Beep(int(max(37, min(32767, freq))), int(ms))
            except Exception:
                print("\a", end="", flush=True)

    threading.Thread(target=lavoro, daemon=True).start()
