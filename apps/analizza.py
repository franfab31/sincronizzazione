"""Analisi di una registrazione.

    python apps/analizza.py rapporto            # quanto e' allineata e completa (l'ultima registrazione)
    python apps/analizza.py rapporto --tutte    # tutte, con una tabella finale
    python apps/analizza.py rivedi              # video + EEG degli occhi, frame per frame
    python apps/analizza.py rivedi --t 125.3    # parti da quell'istante (i secondi del rapporto)

Senza indicare la cartella si usa l'ultima registrazione in registrazioni/; si puo' anche darla
(es. analizza.py rivedi registrazioni/20261201_121744).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

QUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, QUI)

from ev_sync.report import analyze  # noqa: E402


def _tutte():
    """Le cartelle delle registrazioni, dalla piu' vecchia alla piu' recente."""
    return sorted(d for d in glob.glob(os.path.join(QUI, "registrazioni", "*")) if os.path.isdir(d))


def _ultima():
    t = _tutte()
    return t[-1] if t else None


# ====================================================================== rivedi
ALTEZZA_GRAFICO = 240
FINESTRE = [1.0, 3.0, 6.0]  # secondi di EEG mostrati attorno al frame


def _riv_carica(cartella):
    with open(os.path.join(cartella, "frames.csv")) as fh:
        frames = list(csv.DictReader(fh))
    t_frame = np.array([float(r["t_eeg"]) for r in frames])
    completo = [r["completo"] == "1" for r in frames]
    fase = [r.get("fase", "registrazione") for r in frames]
    with open(os.path.join(cartella, "eeg.csv")) as fh:
        righe = sorted(csv.DictReader(fh), key=lambda r: int(r["n"]))   # i ritardatari sono scritti piu' in basso
    t_eeg = np.array([float(r["t"]) for r in righe])
    occhi = np.array([(float(r["AF3"]) + float(r["AF4"])) / 2 for r in righe])
    with open(os.path.join(cartella, "info.json")) as fh:
        info = json.load(fh)
    # la finestra EEG di ogni frame: dal primo all'ultimo campione consegnato con lui (colonna frame di eeg.csv)
    passo = 1.0 / float(info.get("eeg_hz") or info.get("eeg_hz_stimati") or 256.0)
    per_frame = {}
    if righe and "frame" in righe[0]:
        for r in righe:
            if r["frame"] != "":
                a, b = per_frame.get(r["frame"], (float("inf"), float("-inf")))
                t = float(r["t"])
                per_frame[r["frame"]] = (min(a, t), max(b, t))
    finestre = [None if r["frame"] not in per_frame else (per_frame[r["frame"]][0], per_frame[r["frame"]][1] + passo)
                for r in frames]
    return t_frame, completo, fase, t_eeg, occhi, info, finestre


def _riv_grafico(larghezza, t_eeg, occhi, t_c, fin_eeg, lo, hi, finestra):
    """Il grafico dell'EEG nei 'finestra' secondi attorno all'istante t_c del frame."""
    g = np.full((ALTEZZA_GRAFICO, larghezza, 3), 255, np.uint8)
    t0, t1 = t_c - finestra / 2, t_c + finestra / 2
    x = lambda t: int((t - t0) / (t1 - t0) * (larghezza - 1))  # noqa: E731
    y = lambda v: int(ALTEZZA_GRAFICO - 25 - (v - lo) / (hi - lo) * (ALTEZZA_GRAFICO - 45))  # noqa: E731

    # griglia ogni 0,5 s (la scritta e' il tempo rispetto al frame)
    passo = 0.25 if finestra <= 1.0 else 0.5
    k = np.ceil((t0 - t_c) / passo)
    while t_c + k * passo <= t1:
        xx = x(t_c + k * passo)
        cv2.line(g, (xx, 0), (xx, ALTEZZA_GRAFICO - 20), (225, 225, 225), 1)
        cv2.putText(g, f"{k * passo:+.2f}", (xx - 18, ALTEZZA_GRAFICO - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)
        k += 1

    # la finestra di EEG consegnata insieme a questo frame (dai campioni veri del file)
    if fin_eeg is not None:
        cv2.rectangle(g, (x(fin_eeg[0]), 0), (max(x(fin_eeg[1]), x(fin_eeg[0]) + 1), ALTEZZA_GRAFICO - 20),
                      (215, 235, 255), -1)

    # la traccia
    sel = (t_eeg >= t0) & (t_eeg <= t1)
    if sel.sum() > 1:
        punti = np.array([[x(t), y(v)] for t, v in zip(t_eeg[sel], occhi[sel])], np.int32)
        cv2.polylines(g, [punti], False, (40, 40, 40), 1, cv2.LINE_AA)

    cv2.line(g, (x(t_c), 0), (x(t_c), ALTEZZA_GRAFICO - 20), (0, 0, 255), 2)  # il frame
    cv2.putText(g, "EEG occhi (AF3+AF4)/2", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
    return g


def cmd_rivedi(a):
    cartella = a.registrazione or _ultima()
    if cartella is None:
        print("nessuna registrazione in registrazioni/")
        return 1
    print(f"registrazione: {cartella}")
    t_frame, completo, fase, t_eeg, occhi, info, finestre = _riv_carica(cartella)
    lo, hi = np.percentile(occhi, 1), np.percentile(occhi, 99.5)
    margine = 0.1 * (hi - lo)
    lo, hi = lo - margine, hi + margine
    print(f"{len(t_frame)} frame ({fase.count('calibrazione')} del gesto), {len(t_eeg)} campioni EEG, "
          f"EEG = video + {info['offset_ms']:.1f} ms")
    print("Tasti: spazio play/pausa  d/a o ./. un frame  l/j +/-1 s  +/- zoom  ESC/q esci")

    cap = cv2.VideoCapture(os.path.join(cartella, "video.mp4"))
    n_frame = min(len(t_frame), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 and len(t_frame) > 1:
        passo = np.median(np.diff(t_frame))
        fps = 1.0 / passo if passo > 0 else 30.0
    fps = fps if fps > 0 else 30.0
    passo_frame = 1.0 / fps
    k, play, zoom = 0, False, 1
    if getattr(a, "t", None) is not None:          # --t: parti da quel secondo (1 s prima, per vedere l'arrivo)
        k = int(np.searchsorted(t_frame - t_frame[0], a.t - 1.0))
        k = max(0, min(n_frame - 1, k))
    prossima_scadenza = None
    img, k_letto = None, -1
    while True:
        if k != k_letto:
            if k != k_letto + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, img = cap.read()
            if not ok:
                break
            k_letto = k
        g = _riv_grafico(img.shape[1], t_eeg, occhi, t_frame[k], finestre[k], lo, hi, FINESTRE[zoom])
        vista = img.copy()
        dt_s = t_frame[k] - t_frame[0]
        testo = f"frame {k}/{n_frame - 1}   t = {dt_s:6.3f} s ({dt_s * 1000:.1f} ms)"
        if not completo[k]:
            testo += "   (EEG incompleto)"
        cv2.putText(vista, testo, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if fase[k] == "calibrazione":
            cv2.putText(vista, "GESTO (calibrazione)", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        cv2.imshow("rivedi", np.vstack([vista, g]))

        if play:
            if prossima_scadenza is None:
                prossima_scadenza = time.perf_counter() + passo_frame
            attesa_ms = max(1, round((prossima_scadenza - time.perf_counter()) * 1000))
        else:
            prossima_scadenza = None
            attesa_ms = 0
        tasto = cv2.waitKey(attesa_ms) & 0xFF
        if tasto == 27 or tasto in (ord("q"), ord("Q")):
            break
        elif tasto == ord(" "):
            play = not play
            prossima_scadenza = time.perf_counter() + passo_frame if play else None
        elif tasto in (ord("d"), ord("D"), ord(".")):
            play = False
            prossima_scadenza = None
            k += 1
        elif tasto in (ord("a"), ord("A"), ord(",")):
            play = False
            prossima_scadenza = None
            k -= 1
        elif tasto in (ord("l"), ord("L")):
            k += 30
            prossima_scadenza = time.perf_counter() + passo_frame if play else None
        elif tasto in (ord("j"), ord("J")):
            k -= 30
            prossima_scadenza = time.perf_counter() + passo_frame if play else None
        elif tasto in (ord("+"), ord("=")):
            zoom = max(0, zoom - 1)
        elif tasto == ord("-"):
            zoom = min(len(FINESTRE) - 1, zoom + 1)
        elif play:
            k += 1
            prossima_scadenza += passo_frame
        k = max(0, min(n_frame - 1, k))
        if play and k == n_frame - 1:
            play = False
    cap.release()
    cv2.destroyAllWindows()
    return 0


# ====================================================================== rapporto
def _rap_stampa(r, dettagli: bool):
    print(f"\n=== {os.path.basename(r['cartella'])}   (EEG = video + {r['offset_ms']:.1f} ms, canale {r['canale']})")
    if r.get("interrotta"):
        p = r.get("perdita") or {}
        print(f"INTERROTTA: sincronizzazione persa ({p.get('motivo', '?')}); la parte successiva e' in un'altra cartella")
    print(f"dati:      {r['frame']} frame, {r['durata_s']:.1f} s, {r['campioni_eeg']} campioni EEG")
    if dettagli:
        for c in r["chiusure"]:
            nota = ("   (gesto: non conta)" if c.get("gesto") else
                    "   <- anomala" if c.get("anomala") else "")
            err = "non trovata nell'EEG" if c["chiusura_ms"] is None else f"errore {c['chiusura_ms']:+6.1f} ms"
            print(f"   {c['t_s']:7.2f} s  durata {c['durata_s']:.2f} s   {err}{nota}")
    print(f"chiusure:  {r['chiusure_video']} nel video dopo il gesto, {r['chiusure_trovate_eeg']} ritrovate nell'EEG")
    if r.get("controlli"):
        print("bip di controllo (errore mediano della chiusura dopo ogni gruppo):")
        for nome, g in sorted(r["controlli"].items(), key=lambda kv: kv[1]["t_s"] if kv[1]["t_s"] is not None else 1e9):
            ch = g["chiusure"]
            print(f"   {nome:<5} a {g['t_s'] or 0:7.1f} s: {g['trovate']}/{g['bip']} chiusure, "
                  + ("--" if ch is None else f"{ch['mediana']:+6.1f} ms"))
    m = r["metriche"]
    f = lambda x, fmt="+.1f": "--" if x is None else format(x, fmt)  # noqa: E731
    print(f"METRICHE ({m['punti_di_controllo']} chiusure di controllo):")
    print(f"   offset residuo   {f(m['offset_residuo_ms'])} ms")
    print(f"   jitter           {f(m['jitter_mad_ms'], '.1f')} ms (1,4826 x MAD), 95% entro {f(m['jitter_p95_ms'], '.1f')} ms")
    print(f"   deriva           {f(m['deriva_ms_al_minuto'])} ms/min"
          + ("" if m["deriva_tra_gruppi_ms"] is None else f", ultimo - primo gruppo {m['deriva_tra_gruppi_ms']:+.1f} ms"))
    print(f"   perdite EEG      {m['eeg_persi_percentuale']:.2f}% dei campioni, buco max {m['buco_eeg_max_ms']:.0f} ms")
    print(f"   perdite video    {m['frame_persi_camera']} frame ({m['frame_persi_percentuale']:.2f}%), "
          f"buco max {m['buco_video_max_ms']:.0f} ms; {m['frame_eeg_incompleto']} frame con EEG incompleto")
    sa, an = r.get("metriche_senza_anomali"), r.get("anomali") or {}
    if an.get("chiusure") and sa:
        print(f"   senza i {len(an['chiusure'])} valori anomali: offset {sa['offset_residuo_ms']:+.1f} ms, "
              f"jitter {sa['jitter_mad_ms']:.1f} ms, 95% entro {sa['jitter_p95_ms']:.1f} ms, max {sa['max_assoluto_ms']:.0f} ms")
        print("   anomali (da guardare con rivedi --t): " + ", ".join(f"{a['t_s']:.1f} s ({a['errore_ms']:+.0f} ms)"
                                                            for a in an["chiusure"]))
    print(f"ESITO:     {r['esito']}")


def _rap_grafico(r, nome):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    ok = [c for c in r["chiusure"] if c["chiusura_ms"] is not None and not c.get("gesto")]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.axhspan(-r["tolleranza_ms"], r["tolleranza_ms"], color="#e8f4e8", label=f"±{r['tolleranza_ms']:.0f} ms")
    ax.axhline(0, color="#888", lw=0.8)
    ax.plot([c["t_s"] for c in ok], [c["chiusura_ms"] for c in ok], "o", color="#1f6fb2", label="chiusura (EEG - video)")
    ax.set_xlabel("tempo dall'inizio della registrazione [s]")
    ax.set_ylabel("EEG - video [ms]")
    ax.set_title(f"{os.path.basename(r['cartella'])}: {r['esito']}", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(nome, dpi=120)
    plt.close(fig)
    return True


def cmd_rapporto(a):
    tutte = _tutte()
    cartelle = tutte if a.tutte else (a.registrazioni or tutte[-1:])
    if not cartelle:
        print("nessuna registrazione in registrazioni/")
        return 1
    rapporti = []
    for c in cartelle:
        r = analyze(c)
        _rap_stampa(r, a.dettagli)
        with open(os.path.join(c, "rapporto.json"), "w") as fh:
            json.dump(r, fh, indent=2)
        if _rap_grafico(r, os.path.join(c, "rapporto.png")):
            print(f"grafico:   {os.path.join(c, 'rapporto.png')}")
        rapporti.append(r)
    if len(rapporti) > 1:
        nan = float("nan")
        v = lambda x: nan if x is None else x  # noqa: E731
        print("\nregistrazione        durata  offset  jitter  deriva   EEG persi  frame persi  esito")
        for r in rapporti:
            m = r["metriche"]
            print(f"{os.path.basename(r['cartella']):18s} {r['durata_s']:7.0f}s  {v(m['offset_residuo_ms']):+6.1f}  "
                  f"{v(m['jitter_mad_ms']):6.1f}  {v(m['deriva_ms_al_minuto']):+6.1f}  {m['eeg_persi_percentuale']:8.2f}%  "
                  f"{m['frame_persi_camera']:6d}       {r['esito']}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Analisi di una registrazione: rapporto | rivedi.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rapporto", help="quanto e' allineata e completa")
    p.add_argument("registrazioni", nargs="*", help="cartelle (default: l'ultima)")
    p.add_argument("--tutte", action="store_true", help="tutte le registrazioni, con una tabella finale")
    p.add_argument("--dettagli", action="store_true", help="elenca anche ogni chiusura con il suo errore")
    p = sub.add_parser("rivedi", help="video + EEG degli occhi, frame per frame")
    p.add_argument("registrazione", nargs="?", help="cartella (default: l'ultima)")
    p.add_argument("--t", type=float, default=None, metavar="SECONDI", help="parti da questo istante (1 s prima)")
    a = ap.parse_args()
    return cmd_rapporto(a) if a.cmd == "rapporto" else cmd_rivedi(a)


if __name__ == "__main__":
    sys.exit(main())
