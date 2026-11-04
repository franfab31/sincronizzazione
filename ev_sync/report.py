from __future__ import annotations

import csv
import json
import os

from .closure_counter import Closure, ClosureCounter, fronte_ear
from .eog_closures import fronte_eeg, pendenza


def load(folder: str) -> dict:
    with open(os.path.join(folder, "frames.csv")) as fh:
        frames = list(csv.DictReader(fh))
    with open(os.path.join(folder, "eeg.csv")) as fh:
        lettore = csv.reader(fh)
        intestazione = next(lettore)


        i_af3, i_af4 = intestazione.index("AF3"), intestazione.index("AF4")
        eeg = [[float(x) if x != "" else float("nan") for x in r] for r in lettore]
    with open(os.path.join(folder, "info.json")) as fh:
        info = json.load(fh)
    return {
        "t_frame": [float(r["t_eeg"]) for r in frames],
        "ear": [float(r["ear"]) if r.get("ear") else None for r in frames],
        "completo": [r["completo"] == "1" for r in frames],
        "attesa_ms": [float(r["attesa_ms"]) for r in frames],
        "fase": [r.get("fase", "registrazione") for r in frames],
        "n": [int(r[0]) for r in eeg],
        "t_eeg": [r[1] for r in eeg],
        "occhi": [(r[i_af3] + r[i_af4]) / 2.0 for r in eeg],
        "AF3": [r[i_af3] for r in eeg],
        "AF4": [r[i_af4] for r in eeg],
        "canali": [c for c in intestazione[2:] if c not in ("frontal", "frame")],
        "info": info,
    }


def video_closures(t: list[float], ear: list[float | None], min_closed_s: float = 0.25) -> list[Closure]:
    cc = ClosureCounter(n_required=10 ** 9, min_closed_s=min_closed_s, max_closed_s=5.0, max_gap_s=1e9)
    for ti, e in zip(t, ear):
        cc.push(ti, e)
    return cc.closures


def fronte_eeg_vicino(t_video: float, t_eeg: list[float], d: list[float],
                      max_shift_s: float = 0.25, min_pendenza: float = 500.0) -> float | None:
    f = fronte_eeg(t_eeg, d, t_video - max_shift_s, t_video + max_shift_s, +1)
    if f is None or f[1] < min_pendenza:
        return None
    return f[0]


def percentile(v: list[float], p: float) -> float:
    s = sorted(v)
    return s[min(int(p * len(s)), len(s) - 1)] if s else float("nan")


def analyze(folder: str, tolerance_ms: float = 100.0) -> dict:
    d = load(folder)
    t_frame, t_eeg, n = d["t_frame"], d["t_eeg"], d["n"]
    r = {"cartella": os.path.abspath(folder), "offset_ms": d["info"].get("offset_ms"),
         "tolleranza_ms": tolerance_ms}


    r["frame"] = len(t_frame)
    r["frame_gesto"] = d["fase"].count("calibrazione")
    r["durata_s"] = t_frame[-1] - t_frame[0] if t_frame else 0.0
    r["frame_incompleti"] = sum(1 for x in d["completo"] if not x)
    passi = [b - a for a, b in zip(t_frame, t_frame[1:])]
    r["buco_video_max_ms"] = max(passi) * 1e3 if passi else 0.0
    r["campioni_eeg"] = len(n)
    r["campioni_eeg_mancanti"] = sum(b - a - 1 for a, b in zip(n, n[1:]) if b > a + 1)
    r["buco_eeg_max_ms"] = max((b - a for a, b in zip(t_eeg, t_eeg[1:])), default=0.0) * 1e3
    attese = [a for a, f in zip(d["attesa_ms"], d["fase"]) if f == "registrazione"]
    r["attesa_ms"] = {"mediana": percentile(attese, 0.5), "p95": percentile(attese, 0.95),
                      "max": max(attese, default=float("nan"))}


    righe = []
    canale = d["info"].get("canale_occhi") or "frontale"
    segnale = {"frontale": d["occhi"], "AF3": d["AF3"], "AF4": d["AF4"]}.get(canale, d["occhi"])
    r["metodo"] = "pendenza"
    r["canale"] = canale
    dv = pendenza(t_eeg, segnale) if len(t_eeg) >= 10 else []
    for c in video_closures(t_frame, d["ear"]):
        tv = fronte_ear(t_frame, d["ear"], c.t_close, -1) or c.t_close
        tp = fronte_eeg_vicino(tv, t_eeg, dv) if dv else None
        righe.append({"t_s": c.t_close - t_frame[0], "durata_s": c.duration,
                      "chiusura_ms": None if tp is None else (tp - tv) * 1e3})
    r["chiusure"] = righe
    r["chiusure_video"] = len(righe)
    trovate = [x for x in righe if x["chiusura_ms"] is not None]
    r["chiusure_trovate_eeg"] = len(trovate)
    errori = [x["chiusura_ms"] for x in trovate]
    if errori:
        r["errore_ms"] = {"mediana": percentile(errori, 0.5),
                          "p95_assoluto": percentile([abs(x) for x in errori], 0.95),
                          "max_assoluto": max(abs(x) for x in errori)}
        r["dentro_tolleranza"] = sum(1 for x in errori if abs(x) <= tolerance_ms) / len(errori)

        pt = [(x["t_s"], x["chiusura_ms"]) for x in trovate]
        if len(pt) >= 3 and pt[-1][0] - pt[0][0] > 10:
            mx = sum(p[0] for p in pt) / len(pt)
            my = sum(p[1] for p in pt) / len(pt)
            sxx = sum((p[0] - mx) ** 2 for p in pt)
            b = sum((p[0] - mx) * (p[1] - my) for p in pt) / sxx
            resid = sum((p[1] - my - b * (p[0] - mx)) ** 2 for p in pt) / (len(pt) - 2)
            r["deriva_ms_al_minuto"] = b * 60
            r["deriva_incertezza_ms_al_minuto"] = (resid / sxx) ** 0.5 * 60
        else:
            r["deriva_ms_al_minuto"] = None
    r["esito"] = esito(r)
    return r


def esito(r: dict) -> str:
    if not r.get("errore_ms"):
        return "NON VERIFICABILE: nessuna chiusura degli occhi trovata sia nel video sia nell'EEG"
    problemi = []
    if r["errore_ms"]["max_assoluto"] > r["tolleranza_ms"]:
        problemi.append(f"errore massimo oltre {r['tolleranza_ms']:.0f} ms")
    mancanti = r["campioni_eeg_mancanti"] / max(1, r["campioni_eeg"] + r["campioni_eeg_mancanti"])
    if mancanti > 0.02 or r["buco_eeg_max_ms"] > 100:
        problemi.append(f"EEG mancante ({mancanti * 100:.1f}%, buco massimo {r['buco_eeg_max_ms']:.0f} ms)")
    if r["frame_incompleti"] > 0.02 * r["frame"]:
        problemi.append(f"{r['frame_incompleti']} frame con EEG incompleto")
    deriva = r.get("deriva_ms_al_minuto")
    if deriva is not None:
        sicura = abs(deriva) > 3 * r["deriva_incertezza_ms_al_minuto"]
        conta = abs(deriva) * r["durata_s"] / 60 > 10
        if sicura and conta:
            problemi.append(f"deriva di {deriva:+.1f} ms al minuto")
    return "OK" if not problemi else "ATTENZIONE: " + ", ".join(problemi)
