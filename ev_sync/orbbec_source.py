"""Video: la camera Orbbec Gemini 335, letta con il suo SDK (pyorbbecsdk, SDK v2).

Prende solo l'immagine a colori: la profondita' a questo programma non serve.

t_camera e' il tempo del frame secondo l'orologio della camera (timestamp hardware, in
microsecondi): e' un istante misurato dalla camera stessa, non un contatore di frame. ClockMapper
lo porta sull'orologio comune con la retta dal basso e
toglie il ritardo variabile di USB e driver. Se la camera non da' il timestamp hardware (su
Windows servono i metadati registrati, vedi README) si ripiega sul tempo di sistema dell'SDK
e, in ultimo, sull'istante di arrivo. Quale dei tre si usa si decide al primo frame e resta
quello per tutta la sessione, perche' la retta dal basso vuole sempre lo stesso orologio.

Un ritardo fisso (per esempio un timestamp preso a inizio o a fine esposizione invece che a
meta') non conta: lo toglie la calibrazione del gesto.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .clock import local_clock

try:
    import pyorbbecsdk as ob
except ImportError:     # open() dira' cosa manca
    ob = None

ATTESA_MS = 100         # quanto aspetta wait_for_frames ogni volta [ms]
NIENTE_FRAME_S = 3.0    # se per questo tempo non arriva nessun frame, read() rinuncia [s]

# i tempi che il frame puo' dare, dal migliore: (nome per i messaggi, metodo del frame)
TEMPI = (("hardware", "get_timestamp_us"), ("sistema", "get_system_timestamp_us"))


@dataclass
class CameraFrame:
    id: int             # numero del frame ricevuto, da 0
    t_arrival: float    # istante di arrivo al PC, sull'orologio comune [s]
    t_camera: float     # tempo del frame secondo la camera [s]
    img: Any            # l'immagine (array numpy di OpenCV, colori in ordine BGR)


class OrbbecSource:
    def __init__(self, width: int = 640, height: int = 480, fps: float = 30.0,
                 anti_flicker_50hz: bool = True):
        self._width = width
        self._height = height
        self._fps = fps
        self._anti_flicker = anti_flicker_50hz
        self._pipeline = None       # il collegamento con la camera (SDK)
        self._next_id = 0
        self._modello = "Orbbec"    # nome del dispositivo, letto all'apertura
        self._formato = "?"         # formato dei pixel che manda la camera (RGB, MJPG, ...)
        self._tempo = None          # quale tempo del frame si usa: "hardware", "sistema" o "arrivo"
        self._ultimo_t = None       # l'ultimo t_camera dato

    # ------------------------------------------------------------------ apertura
    def open(self) -> bool:
        if ob is None:
            print("Orbbec: libreria non installata (pip install pyorbbecsdk2)")
            return False
        try:
            if ob.Context().query_devices().get_count() == 0:
                print("Orbbec: nessuna camera collegata")
                return False
            self._pipeline = ob.Pipeline()
            profilo = self._scegli_profilo()
            config = ob.Config()
            config.enable_stream(profilo)
            self._pipeline.start(config)
        except Exception as e:  # l'SDK segnala tutto con eccezioni generiche
            print(f"Orbbec: errore all'apertura ({e})")
            self._pipeline = None
            return False
        self._width, self._height = profilo.get_width(), profilo.get_height()
        self._fps = float(profilo.get_fps())
        self._formato = getattr(profilo.get_format(), "name", str(profilo.get_format()))
        self._imposta_dispositivo()
        return True

    def _scegli_profilo(self):
        """Il profilo colore richiesto: prima in RGB, poi MJPG o YUYV; se nessuno va, quello di default."""
        lista = self._pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        for fmt in (ob.OBFormat.RGB, ob.OBFormat.MJPG, ob.OBFormat.YUYV):
            try:
                return lista.get_video_stream_profile(self._width, self._height, fmt, int(round(self._fps)))
            except Exception:
                continue    # questa combinazione la camera non la offre
        p = lista.get_default_video_stream_profile()
        print(f"Orbbec: {self._width}x{self._height} a {self._fps:g} fps non disponibile, "
              f"uso {p.get_width()}x{p.get_height()} a {p.get_fps()} fps")
        return p

    def _imposta_dispositivo(self) -> None:
        """Nome del modello e anti-sfarfallio a 50 Hz (le luci in Italia), come nel codice dell'eye tracking."""
        try:
            dev = self._pipeline.get_device()
        except Exception:
            return
        try:
            self._modello = dev.get_device_info().get_name()
        except Exception:
            pass
        if not self._anti_flicker:
            return
        try:
            for i in range(dev.get_support_property_count()):
                p = dev.get_supported_property(i)
                if p.name == "OB_PROP_COLOR_ANTI_FLICKER_BOOL":
                    dev.set_bool_property(p.id, True)
                elif p.name == "OB_PROP_COLOR_POWER_LINE_FREQUENCY_INT":
                    dev.set_int_property(p.id, ob.OBPowerLineFreqMode.FREQUENCY_50HZ.value)
        except Exception as e:
            print(f"Orbbec: anti-sfarfallio non impostato ({e})")

    # ------------------------------------------------------------------ lettura
    def read(self) -> CameraFrame | None:
        if self._pipeline is None:
            return None
        limite = time.monotonic() + NIENTE_FRAME_S
        while time.monotonic() < limite:
            frames = self._pipeline.wait_for_frames(ATTESA_MS)
            if frames is None:
                continue                # in 100 ms non e' arrivato niente: si riprova
            t_arrival = local_clock()   # subito, prima di qualsiasi conversione
            colore = frames.get_color_frame()
            if colore is None:
                continue
            img = self._in_bgr(colore)
            if img is None:
                continue
            frame = CameraFrame(id=self._next_id, t_arrival=t_arrival,
                                t_camera=self._t_camera(colore, t_arrival), img=img)
            self._next_id += 1
            return frame
        print(f"Orbbec: nessun frame da {NIENTE_FRAME_S:g} s")
        return None

    def _t_camera(self, colore, t_arrival: float) -> float:
        """Il tempo del frame [s], sempre dallo stesso orologio scelto al primo frame."""
        if self._tempo is None:     # primo frame: si sceglie il migliore disponibile
            self._tempo = "arrivo"
            for nome, metodo in TEMPI:
                if _leggi_us(colore, metodo) is not None:
                    self._tempo = nome
                    break
            print(f"Orbbec: tempo dei frame = {self._tempo}")
        t = None
        if self._tempo == "arrivo":
            t = t_arrival
        else:
            us = _leggi_us(colore, dict(TEMPI)[self._tempo])
            if us is not None:
                t = us / 1e6
        if t is None:               # caso raro: questo frame non ha il tempo; si stima dal precedente
            t = self._ultimo_t + 1.0 / self._fps if self._ultimo_t is not None else t_arrival
        self._ultimo_t = t
        return t

    def _in_bgr(self, colore):
        """L'immagine del frame come la vuole OpenCV (array altezza x larghezza x 3, ordine BGR)."""
        w, h = colore.get_width(), colore.get_height()
        buf = np.frombuffer(colore.get_data(), dtype=np.uint8)
        fmt = colore.get_format()
        try:
            if fmt == ob.OBFormat.RGB:
                return cv2.cvtColor(buf.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
            if fmt == ob.OBFormat.BGR:
                return buf.reshape(h, w, 3).copy()  # copia: i dati appartengono al frame dell'SDK
            if fmt == ob.OBFormat.MJPG:
                return cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if fmt == ob.OBFormat.YUYV:
                return cv2.cvtColor(buf.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
            if fmt == ob.OBFormat.UYVY:
                return cv2.cvtColor(buf.reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY)
        except (ValueError, cv2.error):
            return None             # frame incompleto o corrotto
        print(f"Orbbec: formato {fmt} non gestito")
        return None

    # ------------------------------------------------------------------ il resto
    def fps(self) -> float:
        return self._fps

    def name(self) -> str:
        tempo = f", tempo {self._tempo}" if self._tempo else ""
        return f"{self._modello} ({self._width}x{self._height} {self._formato}{tempo})"

    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None


def _leggi_us(colore, metodo: str):
    """Un tempo del frame in microsecondi, oppure None se il metodo non c'e' o da' 0."""
    f = getattr(colore, metodo, None)
    if f is None:
        return None
    try:
        us = f()
    except Exception:
        return None
    return us if us and us > 0 else None
