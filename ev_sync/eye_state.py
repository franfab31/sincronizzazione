"""Video: occhi aperti o chiusi, con l'EAR (Eye Aspect Ratio).

MediaPipe Face Landmarker trova 478 punti del volto. Per ogni occhio ne usiamo 6:

        p2   p3
    p1          p4        EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|)
        p6   p5

cioe' (altezza dell'occhio) / (larghezza dell'occhio). Aperto: ~0,25-0,35. Chiuso: ~0,03-0,15.
Il modello models/face_landmarker.task va scaricato da MODEL_URL.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

# posizione dei 6 punti (p1..p6) di ogni occhio tra i 478 punti di MediaPipe
LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_EYE = (33, 160, 158, 133, 153, 144)

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")


def eye_aspect_ratio(landmarks, idx, width: int, height: int) -> float:
    """EAR di un occhio. MediaPipe da' i punti in frazioni dell'immagine (0..1): si riportano in
    pixel, altrimenti in un'immagine 640x480 orizzontale e verticale non sarebbero confrontabili."""
    p = [(landmarks[i].x * width, landmarks[i].y * height) for i in idx]
    vert = math.dist(p[1], p[5]) + math.dist(p[2], p[4])
    horiz = math.dist(p[0], p[3])
    return vert / (2.0 * horiz) if horiz > 0 else 0.0


@dataclass
class EyeMeasure:
    ear: float    # EAR medio dei due occhi (alto = aperti)


class EyeState:
    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"modello non trovato: {model_path}\nscaricalo da {MODEL_URL}")
        options = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,  # frame di un video: segue il volto da un frame all'altro
            num_faces=1)
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ms = -1

    def measure(self, img_bgr, t: float) -> EyeMeasure | None:
        """L'EAR del frame (None se non trova un volto). t: istante del frame [s]."""
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # OpenCV usa BGR, MediaPipe RGB
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ms = int(t * 1000.0)
        if ms <= self._last_ms:  # MediaPipe vuole istanti sempre crescenti
            ms = self._last_ms + 1
        self._last_ms = ms
        result = self._landmarker.detect_for_video(image, ms)
        if not result.face_landmarks:
            return None
        lm = result.face_landmarks[0]
        h, w = img_bgr.shape[:2]
        ear = 0.5 * (eye_aspect_ratio(lm, LEFT_EYE, w, h) + eye_aspect_ratio(lm, RIGHT_EYE, w, h))
        return EyeMeasure(ear)

    def close(self) -> None:
        self._landmarker.close()
