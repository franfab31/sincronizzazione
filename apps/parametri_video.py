"""Parametri dal video di una registrazione gia' fatta (non servono ne' camera ne' caschetto).

Rilegge video.mp4 frame per frame e, per ogni frame, salva in parametri_video.csv (nella cartella
della registrazione, riga k = frame k di frames.csv, quindi con lo stesso t_eeg):
  - posa della testa: yaw, pitch, roll [gradi], velocita' angolare della testa [gradi/s];
  - posizione: tx, ty, tz [cm, approssimati], centro (cx, cy) e larghezza del volto nell'immagine;
  - occhi: EAR (media e per occhio), chiusura delle palpebre dai blendshapes (blink_sx, blink_dx);
  - sguardo: dall'iride (sguardo_h, sguardo_v).
Vedi ev_sync/volto.py per le definizioni e i segni. Alla fine stampa un riassunto e lo salva in
parametri_video.json.

    python apps/parametri_video.py                      # l'ultima registrazione
    python apps/parametri_video.py registrazioni/20261123_102647
    python apps/parametri_video.py --tutte              # tutte le registrazioni
    python apps/parametri_video.py --mostra             # guarda i parametri sul video mentre li calcola
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ev_sync.cartelle import RADICE, da_analizzare  # noqa: E402
from ev_sync.volto import AnalizzatoreVolto  # noqa: E402

MODELLO = os.path.join(RADICE, "models", "face_landmarker.task")
MAX_PASSO_VELOCITA_S = 0.1    # la velocita' della testa si calcola solo tra frame vicini (non sul buco gesto -> AVVIO)
TESTA_FERMA_GS = 30.0         # sopra questa velocita' angolare [gradi/s] la testa "si muove"
OCCHI_APERTI = 0.6            # lo sguardo si riassume solo sui frame con EAR > 0,6 x EAR tipico (occhi aperti)

COLONNE = ["frame", "t_video", "t_eeg", "fase", "volto", "yaw", "pitch", "roll", "vel_testa_gs",
           "tx", "ty", "tz", "cx", "cy", "larghezza", "ear", "ear_sx", "ear_dx",
           "blink_sx", "blink_dx", "sguardo_h", "sguardo_v"]


def fmt(x, cifre=4) -> str:
    return "" if x is None else f"{x:.{cifre}f}"


def percentili(v: list[float]) -> dict | None:
    if not v:
        return None
    a = np.asarray(v, dtype=float)
    return {"mediana": float(np.median(a)), "p5": float(np.percentile(a, 5)), "p95": float(np.percentile(a, 95))}


def disegna(img, m, riga, fps_calcolo) -> None:
    """--mostra: iridi, direzione della testa e i valori sul frame."""
    for (x, y) in m.iridi:
        cv2.circle(img, (int(x), int(y)), 3, (0, 255, 0), -1)
    if m.yaw is not None:
        nx, ny = m.naso
        L = 120
        fx = nx + L * math.sin(math.radians(m.yaw))
        fy = ny + L * math.sin(math.radians(m.pitch))     # pitch positivo = testa in giu'
        cv2.line(img, (int(nx), int(ny)), (int(fx), int(fy)), (0, 255, 255), 2)
    testi = [f"frame {riga['frame']}  ({riga['fase']})   {fps_calcolo:.0f} frame/s",
             f"yaw {fmt(m.yaw, 1)}  pitch {fmt(m.pitch, 1)}  roll {fmt(m.roll, 1)} gradi",
             f"tz {fmt(m.tz, 1)} cm   volto {m.larghezza * 100:.0f}% della larghezza",
             f"EAR sx {m.ear_sx:.2f} dx {m.ear_dx:.2f}   blink sx {fmt(m.blink_sx, 2)} dx {fmt(m.blink_dx, 2)}",
             f"sguardo h {m.sguardo_h:+.3f} v {m.sguardo_v:+.3f}"]
    for i, t in enumerate(testi):
        cv2.putText(img, t, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def analizza(cartella: str, mostra: bool) -> dict:
    with open(os.path.join(cartella, "frames.csv")) as fh:
        righe = list(csv.DictReader(fh))
    video = cv2.VideoCapture(os.path.join(cartella, "video.mp4"))
    if not video.isOpened():
        raise RuntimeError(f"non riesco ad aprire {cartella}/video.mp4")
    volto = AnalizzatoreVolto(MODELLO)
    uscita = os.path.join(cartella, "parametri_video.csv")
    print(f"\n{cartella}: {len(righe)} frame da analizzare")

    dati = {c: [] for c in COLONNE}
    prec = None                    # (t, yaw, pitch, roll) dell'ultimo frame con volto
    t0 = time.perf_counter()
    letti = 0
    in_pausa = False
    with open(uscita, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLONNE)
        for k, r in enumerate(righe):
            ok, img = video.read()
            if not ok:
                print(f"  ATTENZIONE: il video finisce al frame {k}, frames.csv ne ha {len(righe)}")
                break
            letti += 1
            t = float(r["t_video"])
            m = volto.measure(img, t)
            vel = None
            if m is not None and m.yaw is not None:
                if prec is not None and 0 < t - prec[0] <= MAX_PASSO_VELOCITA_S:
                    d = math.sqrt((m.yaw - prec[1]) ** 2 + (m.pitch - prec[2]) ** 2 + (m.roll - prec[3]) ** 2)
                    vel = d / (t - prec[0])
                prec = (t, m.yaw, m.pitch, m.roll)
            valori = {"frame": r["frame"], "t_video": r["t_video"], "t_eeg": r["t_eeg"], "fase": r.get("fase", ""),
                      "volto": 0 if m is None else 1, "vel_testa_gs": vel}
            if m is not None:
                valori.update({"yaw": m.yaw, "pitch": m.pitch, "roll": m.roll, "tx": m.tx, "ty": m.ty, "tz": m.tz,
                               "cx": m.cx, "cy": m.cy, "larghezza": m.larghezza,
                               "ear": 0.5 * (m.ear_sx + m.ear_dx), "ear_sx": m.ear_sx, "ear_dx": m.ear_dx,
                               "blink_sx": m.blink_sx, "blink_dx": m.blink_dx,
                               "sguardo_h": m.sguardo_h, "sguardo_v": m.sguardo_v})
            for c in COLONNE:
                dati[c].append(valori.get(c))
            w.writerow([v if isinstance(v, str) else fmt(v) for v in (valori.get(c) for c in COLONNE)])

            if (k + 1) % 1000 == 0:
                print(f"  {k + 1}/{len(righe)} frame ({(k + 1) / (time.perf_counter() - t0):.0f} frame/s)")
            if mostra:
                if m is not None:
                    disegna(img, m, r, (k + 1) / (time.perf_counter() - t0))
                cv2.imshow("parametri video", img)
                tasto = cv2.waitKey(0 if in_pausa else 1) & 0xFF
                if tasto == ord(" "):
                    in_pausa = not in_pausa
                elif tasto == 27:          # ESC: si chiude la finestra, il calcolo continua
                    mostra = False
                    cv2.destroyAllWindows()
    video.release()
    volto.close()
    cv2.destroyAllWindows()

    r = riassunto(dati, letti)
    r["cartella"] = os.path.abspath(cartella)
    r["secondi_di_calcolo"] = time.perf_counter() - t0
    with open(os.path.join(cartella, "parametri_video.json"), "w") as fh:
        json.dump(r, fh, indent=2)
    stampa(r, uscita)
    return r


def riassunto(d: dict, letti: int) -> dict:
    con_volto = sum(d["volto"])
    valide = lambda c: [x for x in d[c] if x is not None]  # noqa: E731
    ear = valide("ear")
    ear_tipico = float(np.median(ear)) if ear else None
    aperti = [i for i, e in enumerate(d["ear"]) if e is not None and ear_tipico and e > OCCHI_APERTI * ear_tipico]
    vel = valide("vel_testa_gs")
    return {
        "frame": letti,
        "frame_con_volto": con_volto,
        "percentuale_con_volto": 100.0 * con_volto / max(1, letti),
        "testa": {"yaw": percentili(valide("yaw")), "pitch": percentili(valide("pitch")),
                  "roll": percentili(valide("roll")),
                  "velocita_gs": percentili(vel),
                  "percentuale_in_movimento": (100.0 * sum(1 for v in vel if v > TESTA_FERMA_GS) / len(vel)) if vel else None},
        "distanza_cm": percentili([-z for z in valide("tz")]),
        "larghezza_volto": percentili(valide("larghezza")),
        "sguardo_occhi_aperti": {
            "frame": len(aperti),
            "h": percentili([d["sguardo_h"][i] for i in aperti]),
            "v": percentili([d["sguardo_v"][i] for i in aperti]),
        },
    }


def stampa(r: dict, uscita: str) -> None:
    def p(x, cifre=1, unita=""):
        if not x:
            return "--"
        return f"{x['mediana']:.{cifre}f}{unita} [5%: {x['p5']:.{cifre}f}, 95%: {x['p95']:.{cifre}f}]"

    t, s = r["testa"], r["sguardo_occhi_aperti"]
    print(f"  salvato {uscita} ({r['secondi_di_calcolo']:.0f} s di calcolo)")
    print(f"  volto trovato in {r['frame_con_volto']}/{r['frame']} frame ({r['percentuale_con_volto']:.1f}%)")
    print(f"  TESTA   yaw   {p(t['yaw'], unita=' gradi')}")
    print(f"          pitch {p(t['pitch'], unita=' gradi')}")
    print(f"          roll  {p(t['roll'], unita=' gradi')}")
    mov = "--" if t["percentuale_in_movimento"] is None else f"{t['percentuale_in_movimento']:.1f}%"
    print(f"          velocita' {p(t['velocita_gs'], unita=' gradi/s')}; in movimento (> {TESTA_FERMA_GS:g} gradi/s) "
          f"{mov} dei frame")
    print(f"  DISTANZA {p(r['distanza_cm'], unita=' cm')} (approssimata)")
    print(f"  SGUARDO (occhi aperti, {s['frame']} frame)  h {p(s['h'], 3)}   v {p(s['v'], 3)}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Parametri dal video di una registrazione.")
    ap.add_argument("cartelle", nargs="*", help="cartelle delle registrazioni (default: l'ultima)")
    ap.add_argument("--tutte", action="store_true", help="tutte le registrazioni in registrazioni/")
    ap.add_argument("--mostra", action="store_true",
                    help="mostra i parametri sul video mentre li calcola (spazio pausa, ESC chiude la finestra)")
    arg = ap.parse_args()
    cartelle = da_analizzare(arg.cartelle, arg.tutte)
    if not cartelle:
        print("nessuna registrazione trovata")
        return 1
    for c in cartelle:
        analizza(c, arg.mostra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
