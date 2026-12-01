"""Parametri del volto da un frame (blocco 2 del piano di tesi): posa della testa, posizione,
occhi e direzione dello sguardo.

Si usa lo stesso modello di eye_state.py (MediaPipe Face Landmarker, 478 punti), chiedendo in piu'
due uscite che il modello sa gia' dare:
  - la MATRICE DI TRASFORMAZIONE del volto (4x4): rotazione e traslazione della testa rispetto a un
    volto "canonico" frontale -> yaw, pitch, roll [gradi] e posizione [cm, approssimata: il modello
    assume una camera standard, non conosce l'ottica della Orbbec];
  - i BLENDSHAPES: 52 punteggi 0..1 (convenzione ARKit), tra cui eyeBlink* (palpebra chiusa) e
    eyeLook* (dove guarda l'occhio). NON sono una misura indipendente: MediaPipe li calcola con una
    piccola rete a partire dagli stessi punti del volto (25/11: correlazione -1,00 con l'EAR e +0,99
    con lo sguardo dall'iride). Servono come controllo di coerenza e per la convenzione dei segni.

Sguardo dall'IRIDE: il centro dell'iride (punti 468 e 473) rispetto agli angoli dell'occhio.
  sguardo_h  ~0 = al centro; positivo = verso la SINISTRA della persona (dal suo punto di vista)
  sguardo_v  positivo = verso l'alto; lo zero NON e' "sguardo dritto" (25/11: +0,085 guardando la
             camera): il centro dell'iride non sta sulla linea degli angoli, con uno scarto personale
Sono rapporti (spostamento / larghezza dell'occhio), non gradi: per avere i gradi (e togliere lo
scarto) serve una calibrazione con punti guardati (compito di sguardo guidato del protocollo).

SEGNI di yaw/pitch/roll, verificati con apps/prova_guidata.py il 01/12 (movimenti di 40-55 gradi):
  yaw   positivo = testa girata alla SINISTRA della persona
  pitch positivo = testa in GIU' (mento verso il petto); negativo = in su
  roll  positivo = testa inclinata verso la spalla DESTRA
Con la camera sotto il viso, guardando dritto pitch ~ -7 gradi: la camera vede il volto dal basso.
Le posizioni "dritto" ripetute differiscono fino a 4-5 gradi. Nelle rotazioni grandi gli angoli si
mescolano: girando la testa di ~50 gradi cambiano anche pitch (~ -13) e roll (~ +-20). Per movimenti
piccoli il mescolamento e' trascurabile.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from .eye_state import LEFT_EYE, MODEL_URL, RIGHT_EYE, eye_aspect_ratio

# occhio DESTRO della persona (a sinistra nell'immagine): angolo esterno, interno, centro dell'iride
OCCHIO_DX = (33, 133, 468)
# occhio SINISTRO della persona: angolo esterno, interno, centro dell'iride
OCCHIO_SX = (263, 362, 473)
PUNTA_NASO = 1


@dataclass
class MisuraVolto:
    # posa della testa [gradi] e posizione [cm] dalla matrice di trasformazione
    yaw: float | None
    pitch: float | None
    roll: float | None
    tx: float | None
    ty: float | None
    tz: float | None
    # posizione nell'immagine: centro del volto (0..1) e larghezza del volto (frazione dell'immagine)
    cx: float
    cy: float
    larghezza: float
    # occhi: EAR di ciascun occhio e punteggio di chiusura dai blendshapes (0 aperto, 1 chiuso)
    ear_sx: float
    ear_dx: float
    blink_sx: float | None
    blink_dx: float | None
    # sguardo: dall'iride (rapporti) e dai blendshapes (punteggi), media dei due occhi
    sguardo_h: float
    sguardo_v: float
    sguardo_h_bs: float | None
    sguardo_v_bs: float | None
    # per disegnare: punta del naso e centri delle iridi, in pixel
    naso: tuple[float, float]
    iridi: tuple[tuple[float, float], tuple[float, float]]


def angoli(R) -> tuple[float, float, float]:
    """yaw, pitch, roll [gradi] da una matrice di rotazione 3x3 (R = Rz(roll) Ry(yaw) Rx(pitch))."""
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, -R[2][0]))))
    pitch = math.degrees(math.atan2(R[2][1], R[2][2]))
    roll = math.degrees(math.atan2(R[1][0], R[0][0]))
    return yaw, pitch, roll


def iride_nell_occhio(p, est: int, int_: int, iride: int) -> tuple[float, float]:
    """Posizione del centro dell'iride rispetto agli angoli dell'occhio (punti in pixel).
    h: 0 = angolo esterno, 1 = angolo interno. v: distanza dalla linea degli angoli, verso l'alto,
    divisa per la larghezza dell'occhio (0 = sulla linea)."""
    ex, ey = p[est]
    ix, iy = p[int_]
    cx, cy = p[iride]
    dx, dy = ix - ex, iy - ey
    l2 = dx * dx + dy * dy
    if l2 <= 0:
        return 0.5, 0.0
    h = ((cx - ex) * dx + (cy - ey) * dy) / l2
    # perpendicolare alla linea degli angoli, scelta in modo che punti verso l'alto nell'immagine
    l = math.sqrt(l2)
    px, py = dy / l, -dx / l
    if py > 0:
        px, py = -px, -py
    mx, my = (ex + ix) / 2.0, (ey + iy) / 2.0
    v = ((cx - mx) * px + (cy - my) * py) / l
    return h, v


class AnalizzatoreVolto:
    """Come EyeState, ma con posa della testa, blendshapes e sguardo. E' piu' lento di qualche ms
    a frame: per ora si usa dopo la registrazione (apps/parametri_video.py), non dal vivo."""

    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"modello non trovato: {model_path}\nscaricalo da {MODEL_URL}")
        options = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True)
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ms = -1

    def measure(self, img_bgr, t: float) -> MisuraVolto | None:
        """I parametri del volto nel frame (None se non trova un volto). t: istante del frame [s]."""
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ms = int(t * 1000.0)
        if ms <= self._last_ms:
            ms = self._last_ms + 1
        self._last_ms = ms
        res = self._landmarker.detect_for_video(image, ms)
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0]
        h, w = img_bgr.shape[:2]
        p = [(q.x * w, q.y * h) for q in lm]

        # posa della testa
        yaw = pitch = roll = tx = ty = tz = None
        if res.facial_transformation_matrixes:
            M = res.facial_transformation_matrixes[0]
            yaw, pitch, roll = angoli([[float(M[i][j]) for j in range(3)] for i in range(3)])
            tx, ty, tz = float(M[0][3]), float(M[1][3]), float(M[2][3])

        # posizione e grandezza del volto nell'immagine
        xs = [q[0] for q in p]
        ys = [q[1] for q in p]
        cx, cy = (min(xs) + max(xs)) / 2.0 / w, (min(ys) + max(ys)) / 2.0 / h
        larghezza = (max(xs) - min(xs)) / w

        # occhi
        ear_sx = eye_aspect_ratio(lm, LEFT_EYE, w, h)
        ear_dx = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
        bs = {}
        if res.face_blendshapes:
            bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
        blink_sx, blink_dx = bs.get("eyeBlinkLeft"), bs.get("eyeBlinkRight")

        # sguardo dall'iride: verso la sinistra della persona = verso l'angolo interno dell'occhio
        # destro e verso l'angolo esterno dell'occhio sinistro
        h_dx, v_dx = iride_nell_occhio(p, *OCCHIO_DX)
        h_sx, v_sx = iride_nell_occhio(p, *OCCHIO_SX)
        sguardo_h = 0.5 * ((h_dx - 0.5) + (0.5 - h_sx))
        sguardo_v = 0.5 * (v_dx + v_sx)

        # sguardo dai blendshapes (convenzione ARKit: Left = occhio sinistro della persona; confermata il 25/11
        # dalla correlazione +0,99 con lo sguardo dall'iride)
        sguardo_h_bs = sguardo_v_bs = None
        if bs:
            sguardo_h_bs = 0.5 * ((bs["eyeLookOutLeft"] - bs["eyeLookInLeft"])
                                  + (bs["eyeLookInRight"] - bs["eyeLookOutRight"]))
            sguardo_v_bs = 0.5 * ((bs["eyeLookUpLeft"] + bs["eyeLookUpRight"])
                                  - (bs["eyeLookDownLeft"] + bs["eyeLookDownRight"]))

        return MisuraVolto(yaw, pitch, roll, tx, ty, tz, cx, cy, larghezza, ear_sx, ear_dx,
                           blink_sx, blink_dx, sguardo_h, sguardo_v, sguardo_h_bs, sguardo_v_bs,
                           p[PUNTA_NASO], (p[OCCHIO_DX[2]], p[OCCHIO_SX[2]]))

    def close(self) -> None:
        self._landmarker.close()
