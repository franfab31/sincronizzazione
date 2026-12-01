"""Prova della camera Orbbec da sola (senza caschetto): si apre, si vede e si misura.

    python apps/prova_camera.py              # 30 s, ESC per uscire prima
    python apps/prova_camera.py --secondi 60

Alla fine stampa: quanti frame, fps reali, quale tempo dei frame si usa (deve essere "hardware":
se dice "sistema" o "arrivo" mancano i metadati di Windows, vedi LEGGIMI), la deriva della camera
rispetto al PC e il ritardo di arrivo sopra la retta dal basso (quanto USB e driver ritardano i
frame, e quanto variano).
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2

QUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # la cartella versione_3
sys.path.insert(0, QUI)

from ev_sync.clock import local_clock  # noqa: E402
from ev_sync.clock_mapper import ClockMapper  # noqa: E402
from ev_sync.orbbec_source import OrbbecSource  # noqa: E402


def percentili(valori):
    v = sorted(valori)
    return v[0], v[len(v) // 2], v[len(v) * 95 // 100], v[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description="Prova della camera Orbbec Gemini 335.")
    ap.add_argument("--secondi", type=float, default=30.0, help="durata della prova")
    ap.add_argument("--senza-finestra", action="store_true", help="non mostrare l'immagine")
    arg = ap.parse_args()

    cam = OrbbecSource(640, 480, 30.0)
    if not cam.open():
        print("Orbbec non trovata")
        return 1
    print(f"camera aperta: {cam.name()}, {cam.fps():g} fps dichiarati")

    mapper = ClockMapper()
    arrivi, ritardi, passi = [], [], []
    t_prec = None
    t_inizio = local_clock()
    while local_clock() < t_inizio + arg.secondi:
        f = cam.read()
        if f is None:
            break
        mapper.observe(f.t_camera, f.t_arrival)
        etichetta = mapper.map(f.t_camera)
        arrivi.append(f.t_arrival)
        if t_prec is not None:
            passi.append((f.t_camera - t_prec) * 1e3)
        t_prec = f.t_camera
        if f.t_arrival > t_inizio + 5.0:        # i primi 5 s servono alla retta per assestarsi
            ritardi.append((f.t_arrival - etichetta) * 1e3)
        if not arg.senza_finestra:
            cv2.putText(f.img, f"frame {f.id}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("prova camera (ESC per uscire)", f.img)
            if cv2.waitKey(1) == 27:
                break
    nome = cam.name()               # dopo i frame: contiene anche il tempo usato
    cam.close()
    if not arg.senza_finestra:
        cv2.destroyAllWindows()

    print(f"\ncamera: {nome}")
    if len(arrivi) < 2:
        print("troppo pochi frame per misurare")
        return 1
    durata = arrivi[-1] - arrivi[0]
    print(f"{len(arrivi)} frame in {durata:.1f} s -> {(len(arrivi) - 1) / durata:.2f} fps reali")
    if passi:
        a, m, p95, b = percentili(passi)
        print(f"passo tra frame secondo la camera: min {a:.2f} ms, mediana {m:.2f} ms, 95% {p95:.2f} ms, max {b:.2f} ms")
    if ritardi:
        a, m, p95, b = percentili(ritardi)
        print(f"ritardo d'arrivo sopra la retta: min {a:.2f} ms, mediana {m:.2f} ms, 95% {p95:.2f} ms, max {b:.2f} ms")
    if mapper.valid():
        print(f"deriva della camera rispetto al PC: {mapper.drift_ppm():.0f} ppm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
