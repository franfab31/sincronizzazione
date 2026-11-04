from __future__ import annotations

import argparse
import csv
import functools
from fractions import Fraction
import glob
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import webbrowser

import cv2
import numpy as np

QUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, QUI)

from ev_sync.eog_closures import find_eye_peaks
from ev_sync.report import analyze


def _tutte():
    return sorted(d for d in glob.glob(os.path.join(QUI, "registrazioni", "*")) if os.path.isdir(d))


def _ultima():
    t = _tutte()
    return t[-1] if t else None


ALTEZZA_GRAFICO = 240
FINESTRE = [1.0, 3.0, 6.0]


def _riv_carica(cartella):
    with open(os.path.join(cartella, "frames.csv")) as fh:
        frames = list(csv.DictReader(fh))
    t_frame = np.array([float(r["t_eeg"]) for r in frames])
    completo = [r["completo"] == "1" for r in frames]
    fase = [r.get("fase", "registrazione") for r in frames]
    with open(os.path.join(cartella, "eeg.csv")) as fh:
        righe = list(csv.DictReader(fh))
    t_eeg = np.array([float(r["t"]) for r in righe])
    occhi = np.array([(float(r["AF3"]) + float(r["AF4"])) / 2 for r in righe])
    with open(os.path.join(cartella, "info.json")) as fh:
        info = json.load(fh)
    return t_frame, completo, fase, t_eeg, occhi, info


def _riv_grafico(larghezza, t_eeg, occhi, t_c, t_next, lo, hi, finestra):
    g = np.full((ALTEZZA_GRAFICO, larghezza, 3), 255, np.uint8)
    t0, t1 = t_c - finestra / 2, t_c + finestra / 2
    x = lambda t: int((t - t0) / (t1 - t0) * (larghezza - 1))
    y = lambda v: int(ALTEZZA_GRAFICO - 25 - (v - lo) / (hi - lo) * (ALTEZZA_GRAFICO - 45))


    passo = 0.25 if finestra <= 1.0 else 0.5
    k = np.ceil((t0 - t_c) / passo)
    while t_c + k * passo <= t1:
        xx = x(t_c + k * passo)
        cv2.line(g, (xx, 0), (xx, ALTEZZA_GRAFICO - 20), (225, 225, 225), 1)
        cv2.putText(g, f"{k * passo:+.2f}", (xx - 18, ALTEZZA_GRAFICO - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)
        k += 1


    cv2.rectangle(g, (x(t_c), 0), (max(x(t_next), x(t_c) + 1), ALTEZZA_GRAFICO - 20), (215, 235, 255), -1)


    sel = (t_eeg >= t0) & (t_eeg <= t1)
    if sel.sum() > 1:
        punti = np.array([[x(t), y(v)] for t, v in zip(t_eeg[sel], occhi[sel])], np.int32)
        cv2.polylines(g, [punti], False, (40, 40, 40), 1, cv2.LINE_AA)

    cv2.line(g, (x(t_c), 0), (x(t_c), ALTEZZA_GRAFICO - 20), (0, 0, 255), 2)
    cv2.putText(g, "EEG occhi (AF3+AF4)/2", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
    return g


def cmd_rivedi(a):
    cartella = a.registrazione or _ultima()
    if cartella is None:
        print("nessuna registrazione in registrazioni/")
        return 1
    print(f"registrazione: {cartella}")
    t_frame, completo, fase, t_eeg, occhi, info = _riv_carica(cartella)
    lo, hi = np.percentile(occhi, 1), np.percentile(occhi, 99.5)
    margine = 0.1 * (hi - lo)
    lo, hi = lo - margine, hi + margine
    print(f"{len(t_frame)} frame ({fase.count('calibrazione')} del gesto), {len(t_eeg)} campioni EEG, "
          f"EEG = video + {info['offset_ms']:.1f} ms")
    print("Tasti: spazio play/pausa  d/a un frame  l/j +/-1 s  +/- zoom  ESC esci")

    cap = cv2.VideoCapture(os.path.join(cartella, "video.mp4"))
    n_frame = min(len(t_frame), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    k, play, zoom = 0, False, 1
    img, k_letto = None, -1
    while True:
        if k != k_letto:
            if k != k_letto + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, img = cap.read()
            if not ok:
                break
            k_letto = k
        t_next = t_frame[k + 1] if k + 1 < len(t_frame) else t_frame[k] + 1 / 30
        g = _riv_grafico(img.shape[1], t_eeg, occhi, t_frame[k], t_next, lo, hi, FINESTRE[zoom])
        vista = img.copy()
        testo = f"frame {k}/{n_frame - 1}   t = {t_frame[k] - t_frame[0]:6.2f} s"
        if not completo[k]:
            testo += "   (EEG incompleto)"
        cv2.putText(vista, testo, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if fase[k] == "calibrazione":
            cv2.putText(vista, "GESTO (calibrazione)", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        cv2.imshow("rivedi", np.vstack([vista, g]))

        tasto = cv2.waitKey(33 if play else 0) & 0xFF
        if tasto == 27:
            break
        elif tasto == ord(" "):
            play = not play
        elif tasto == ord("d"):
            k += 1
        elif tasto == ord("a"):
            k -= 1
        elif tasto == ord("l"):
            k += 30
        elif tasto == ord("j"):
            k -= 30
        elif tasto in (ord("+"), ord("=")):
            zoom = max(0, zoom - 1)
        elif tasto == ord("-"):
            zoom = min(len(FINESTRE) - 1, zoom + 1)
        elif play:
            k += 1
        k = max(0, min(n_frame - 1, k))
        if play and k == n_frame - 1:
            play = False
    cap.release()
    cv2.destroyAllWindows()
    return 0


def _rap_stampa(r):
    info = f"{r['frame']} frame ({r['frame_gesto']} del gesto), {r['durata_s']:.1f} s"
    print(f"\n=== {os.path.basename(r['cartella'])}   (EEG = video + {r['offset_ms']:.1f} ms)")
    print(f"dati:      {info}, {r['campioni_eeg']} campioni EEG")
    print(f"completi:  frame incompleti {r['frame_incompleti']}, campioni EEG mancanti "
          f"{r['campioni_eeg_mancanti']}, buco video max {r['buco_video_max_ms']:.0f} ms, "
          f"buco EEG max {r['buco_eeg_max_ms']:.0f} ms")
    a = r["attesa_ms"]
    print(f"dal vivo:  attesa di consegna mediana {a['mediana']:.0f} ms, p95 {a['p95']:.0f} ms, max {a['max']:.0f} ms")
    print(f"chiusure:  {r['chiusure_video']} nel video, {r['chiusure_trovate_eeg']} ritrovate nell'EEG")
    for c in r["chiusure"]:
        if c["chiusura_ms"] is None:
            print(f"   {c['t_s']:7.2f} s  durata {c['durata_s']:.2f} s   non trovata nell'EEG")
        else:
            print(f"   {c['t_s']:7.2f} s  durata {c['durata_s']:.2f} s   chiusura {c['chiusura_ms']:+6.1f} ms")
    if r.get("errore_ms"):
        e = r["errore_ms"]
        deriva = r.get("deriva_ms_al_minuto")
        print(f"errore EEG - video: mediana {e['mediana']:+.1f} ms, 95% entro {e['p95_assoluto']:.1f} ms, "
              f"massimo {e['max_assoluto']:.1f} ms; dentro i {r['tolleranza_ms']:.0f} ms: "
              f"{r['dentro_tolleranza'] * 100:.0f}%"
              + ("" if deriva is None else
                 f"; deriva {deriva:+.1f} ± {r['deriva_incertezza_ms_al_minuto']:.1f} ms/min"))
    print(f"ESITO:     {r['esito']}")


def _rap_grafico(r, nome):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    ok = [c for c in r["chiusure"] if c["chiusura_ms"] is not None]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.axhspan(-r["tolleranza_ms"], r["tolleranza_ms"], color="#e8f4e8", label=f"tolleranza ±{r['tolleranza_ms']:.0f} ms")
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
    if a.tutte:
        cartelle = tutte
    elif a.registrazioni:
        cartelle = a.registrazioni
    else:
        cartelle = tutte[-1:]
    if not cartelle:
        print("nessuna registrazione in registrazioni/")
        return 1

    rapporti = []
    for c in cartelle:
        r = analyze(c)
        _rap_stampa(r)
        with open(os.path.join(c, "rapporto.json"), "w") as fh:
            json.dump(r, fh, indent=2)
        if _rap_grafico(r, os.path.join(c, "rapporto.png")):
            print(f"grafico:   {os.path.join(c, 'rapporto.png')}")
        rapporti.append(r)

    if len(rapporti) > 1:
        print("\nregistrazione       durata  chiusure  mediana  95%    max    mancanti  incompleti  esito")
        for r in rapporti:
            e = r.get("errore_ms") or {"mediana": float("nan"), "p95_assoluto": float("nan"),
                                       "max_assoluto": float("nan")}
            print(f"{os.path.basename(r['cartella']):18s} {r['durata_s']:6.0f}s  "
                  f"{r['chiusure_trovate_eeg']:3d}/{r['chiusure_video']:<3d}  {e['mediana']:+6.1f}  "
                  f"{e['p95_assoluto']:5.1f}  {e['max_assoluto']:5.1f}  {r['campioni_eeg_mancanti']:8d}  "
                  f"{r['frame_incompleti']:10d}  {r['esito']}")
    return 0


FS = 256.0
FMAX = 40.0
WIN_S = 2.0
PASSO_S = 0.25
REGIONI = {
    "frontale":   ["AF3", "F3", "F4", "AF4", "FC5", "FC6"],
    "occipitale": ["O1", "O2", "P7", "P8"],
    "tutti":      ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"],
}


def spettrogramma(sig):
    w, s = int(WIN_S * FS), int(PASSO_S * FS)
    hann = np.hanning(w)
    f = np.fft.rfftfreq(w, 1 / FS)
    keep = f <= FMAX
    f = f[keep]
    centri, S = [], []
    for i in range(0, len(sig) - w, s):
        seg = (sig[i:i + w] - sig[i:i + w].mean()) * hann
        sp = (np.abs(np.fft.rfft(seg)) ** 2)[keep]
        S.append(np.round(sp).astype(int).tolist())
        centri.append(i + w // 2)
    return np.array(centri, dtype=int), f, S


def carica_dati(folder):
    with open(os.path.join(folder, "frames.csv")) as fh:
        frames = list(csv.DictReader(fh))
    with open(os.path.join(folder, "eeg.csv")) as fh:
        righe = list(csv.DictReader(fh))
    with open(os.path.join(folder, "info.json")) as fh:
        info = json.load(fh)

    t_eeg = np.array([float(r["t"]) for r in righe])
    t0 = t_eeg[0]
    canali = {k: np.array([float(r[k]) for r in righe]) for k in righe[0] if k not in ("n", "t", "frontal", "frame")}
    frontal = (canali["AF3"] + canali["AF4"]) / 2

    spec = {}
    freq = None
    centri = None
    for nome, chs in REGIONI.items():
        chs = [c for c in chs if c in canali]
        if not chs:
            continue
        sig = np.mean([canali[c] for c in chs], axis=0)
        centri, freq, S = spettrogramma(sig)
        spec[nome] = S
    tc = (t_eeg[centri] - t0).round(3).tolist() if centri is not None else []

    frames_t = [round(float(r["t_eeg"]) - t0, 3) for r in frames]
    fase = [r.get("fase", "registrazione") for r in frames]

    gesto = [frames_t[i] for i, f in enumerate(fase) if f == "calibrazione"]
    gesto = [round(gesto[0], 2), round(gesto[-1], 2)] if gesto else None

    picchi = [round(p - t0, 3) for p, _ in find_eye_peaks(list(t_eeg), list(frontal))]


    passo = 2
    fr_t = (t_eeg[::passo] - t0).round(3).tolist()
    fr_v = frontal[::passo].round(1).tolist()


    elettrodi = {
        nome: canali[nome][::passo].round(1).tolist()
        for nome in canali
    }

    return {
        "nome": os.path.basename(folder),
        "offset_ms": round(float(info.get("offset_ms", 0.0)), 1),
        "durata": round(float(t_eeg[-1] - t0), 2),
        "freq": [round(x, 2) for x in freq.tolist()],
        "tc": tc,
        "spec": spec,
        "frames_t": frames_t,
        "fase": fase,
        "gesto": gesto,
        "chiusure": picchi,
        "frontale": {"t": fr_t, "v": fr_v},
        "elettrodi": elettrodi,
    }


def scrivi_html(folder, dati):
    html = PAGINA.replace("/*__DATI__*/", json.dumps(dati))
    out = os.path.join(folder, "esplora.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html)
    return out


def _durata_frame(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return 0.0, 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return (n / fps if fps > 0 else 0.0), n


def _video_valido(webm, durata_attesa, n_atteso):
    if not os.path.exists(webm) or os.path.getsize(webm) == 0:
        return False
    durata, n = _durata_frame(webm)
    if durata_attesa > 0 and abs(durata - durata_attesa) > max(0.5, 0.05 * durata_attesa):
        return False
    if n_atteso > 0 and n < 0.9 * n_atteso:
        return False
    return True


def _scrivi_webm_opencv(mp4, webm, fourcc):
    cap = cv2.VideoCapture(mp4)
    if not cap.isOpened():
        return False
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(webm, cv2.VideoWriter_fourcc(*fourcc), fps, (width, height))
    if not out.isOpened():
        cap.release()
        return False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out.write(frame)
    finally:
        cap.release()
        out.release()
    return os.path.exists(webm) and os.path.getsize(webm) > 0


def _scrivi_h264_pyav(mp4, uscita_mp4):
    import av
    ingresso = av.open(mp4)
    uscita = av.open(uscita_mp4, mode="w", options={"movflags": "+faststart"})
    try:
        stream_in = ingresso.streams.video[0]
        fps = round(float(stream_in.average_rate or 30.0))


        stream_out = uscita.add_stream("libx264", rate=fps,
                                       options={"preset": "ultrafast", "crf": "23",
                                                "g": "1", "keyint_min": "1"})
        stream_out.width = stream_in.codec_context.width
        stream_out.height = stream_in.codec_context.height
        stream_out.pix_fmt = "yuv420p"


        stream_out.codec_context.time_base = Fraction(1, fps)
        for indice, frame in enumerate(ingresso.decode(video=0)):
            frame = frame.reformat(format="yuv420p")
            frame.pts = indice
            frame.time_base = Fraction(1, fps)
            for packet in stream_out.encode(frame):
                uscita.mux(packet)
        for packet in stream_out.encode():
            uscita.mux(packet)
    finally:
        uscita.close()
        ingresso.close()


def prepara_video_browser(folder):
    mp4 = os.path.join(folder, "video.mp4")
    veloce = os.path.join(folder, "video_esplora.mp4")
    webm = os.path.join(folder, "video.webm")
    durata_attesa, n_atteso = _durata_frame(mp4)


    try:
        vecchia = os.path.join(folder, "video_browser.mp4")
        if os.path.exists(vecchia):
            os.remove(vecchia)
    except OSError:
        pass


    if _video_valido(veloce, durata_attesa, n_atteso) or _video_valido(webm, durata_attesa, n_atteso):
        return

    errori = []

    def _prova(fai, dest=webm):
        try:
            fai()
        except Exception as e:
            errori.append(f"{type(e).__name__}: {e}")
        if _video_valido(dest, durata_attesa, n_atteso):
            return True
        try:
            if os.path.exists(dest):
                os.remove(dest)
        except OSError:
            pass
        return False


    if _prova(lambda: _scrivi_h264_pyav(mp4, veloce), veloce):
        return
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg and _prova(lambda: subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", mp4, "-c:v", "libx264",
             "-preset", "ultrafast", "-crf", "23", "-g", "1", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", "-an", veloce], check=True), veloce):
        return

    print("  (H.264 non riuscito: uso il WebM, più lento)")
    for e in errori:
        print(f"   motivo: {e}")
    try:
        if os.path.exists(webm):
            os.remove(webm)
    except OSError:
        return


    if ffmpeg and _prova(lambda: subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", mp4,
             "-c:v", "libvpx-vp9", "-crf", "32", "-b:v", "0", "-an", webm], check=True)):
        return


    if _prova(lambda: _scrivi_webm_opencv(mp4, webm, "VP90")):
        return
    if _prova(lambda: _scrivi_webm_opencv(mp4, webm, "VP80")):
        return


    def _con_pyav():
        import av
        ingresso = av.open(mp4)
        uscita = av.open(webm, mode="w")
        try:
            stream_in = ingresso.streams.video[0]
            fps = round(float(stream_in.average_rate or 30.0))
            stream_out = uscita.add_stream("libvpx-vp9", rate=fps)
            stream_out.width = stream_in.codec_context.width
            stream_out.height = stream_in.codec_context.height
            stream_out.pix_fmt = "yuv420p"
            stream_out.time_base = Fraction(1, fps)
            for indice, frame in enumerate(ingresso.decode(video=0)):
                frame = frame.reformat(format="yuv420p")
                frame.pts = indice
                frame.time_base = stream_out.time_base
                for packet in stream_out.encode(frame):
                    uscita.mux(packet)
            for packet in stream_out.encode():
                uscita.mux(packet)
        finally:
            uscita.close()
            ingresso.close()

    if _prova(_con_pyav):
        return


def scegli_registrazione(tutte):
    ultima = len(tutte)
    print("Registrazioni disponibili:")
    for i, folder in enumerate(tutte, start=1):
        predefinita = " (ultima)" if i == ultima else ""
        print(f"  {i}) {os.path.basename(folder)}{predefinita}")

    while True:
        try:
            scelta = input(f"Quale registrazione vuoi esplorare? [1-{ultima}, Invio = {ultima}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not scelta:
            return tutte[-1]
        try:
            indice = int(scelta)
        except ValueError:
            print(f"Inserisci un numero tra 1 e {ultima}.")
            continue
        if 1 <= indice <= ultima:
            return tutte[indice - 1]
        print(f"Inserisci un numero tra 1 e {ultima}.")


class RangeHandler(http.server.SimpleHTTPRequestHandler):

    def do_GET(self):
        rng = self.headers.get("Range")
        if not rng:
            return super().do_GET()
        path = self.translate_path(self.path)
        try:
            f = open(path, "rb")
        except OSError:
            return self.send_error(404)
        size = os.fstat(f.fileno()).st_size
        m = re.match(r"bytes=(\d*)-(\d*)", rng)
        start = int(m.group(1)) if m and m.group(1) else 0
        end = int(m.group(2)) if m and m.group(2) else size - 1
        end = min(end, size - 1)
        start = min(start, end)
        length = end - start + 1
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        f.seek(start)
        remaining = length
        while remaining > 0:
            chunk = f.read(min(65536, remaining))
            if not chunk:
                break
            try:
                self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                break
            remaining -= len(chunk)
        f.close()

    def log_message(self, *a):
        pass


def cmd_esplora(a):
    folder = a.registrazione
    if folder is None:
        tutte = sorted(d for d in glob.glob(os.path.join(QUI, "registrazioni", "*")) if os.path.isdir(d))
        if not tutte:
            print("nessuna registrazione in registrazioni/")
            return 1
        folder = scegli_registrazione(tutte)
        if folder is None:
            print("selezione annullata")
            return 1
    folder = os.path.abspath(folder)
    if not os.path.exists(os.path.join(folder, "video.mp4")):
        print(f"manca video.mp4 in {folder}")
        return 1

    print(f"registrazione: {folder}")
    print("calcolo spettrogramma...")
    dati = carica_dati(folder)
    print("preparo il video per il browser...")
    prepara_video_browser(folder)
    out = scrivi_html(folder, dati)
    print(f"pagina: {out}")

    porta = a.porta
    for _ in range(20):
        try:
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", porta),
                                                  functools.partial(RangeHandler, directory=folder))
            break
        except OSError:
            porta += 1
    else:
        print("nessuna porta libera")
        return 1

    url = f"http://127.0.0.1:{porta}/esplora.html"
    print(f"\n  apri:  {url}\n  (Ctrl+C per fermare)\n")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nchiuso.")
    srv.server_close()
    return 0


PAGINA = r"""<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Esplora registrazione</title>
<style>
  :root { --bg:#0f1117; --pan:#171a22; --tx:#e6e8ee; --mut:#8b90a0; --bd:#272b36; --acc:#4da3ff; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--tx); font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif; }
  header { padding:10px 16px; border-bottom:1px solid var(--bd); display:flex; gap:14px; align-items:baseline; }
  header h1 { font-size:15px; margin:0; font-weight:600; }
  header .m { color:var(--mut); font-size:12px; }
  .wrap { display:grid; grid-template-columns:minmax(320px,560px) 1fr; gap:16px; padding:16px; align-items:start; }
  @media (max-width:860px){ .wrap { grid-template-columns:1fr; } }
  video { width:100%; background:#000; border-radius:8px; display:block; }
  .pan { background:var(--pan); border:1px solid var(--bd); border-radius:8px; padding:12px 14px; }
  .pan h2 { font-size:12px; text-transform:uppercase; letter-spacing:.04em; color:var(--mut); margin:0 0 8px; }
  .row { display:flex; flex-wrap:wrap; gap:8px 14px; align-items:center; margin-bottom:8px; }
  label.ck { display:inline-flex; align-items:center; gap:6px; cursor:pointer; padding:3px 8px; border:1px solid var(--bd); border-radius:999px; user-select:none; }
  label.ck input { accent-color:var(--acc); }
  .sw { width:11px; height:11px; border-radius:3px; display:inline-block; }
  input[type=number], select { background:#0d0f15; color:var(--tx); border:1px solid var(--bd); border-radius:6px; padding:4px 6px; font:inherit; }
  input[type=number]{ width:62px; }
  .plots { padding:0 16px 24px; }
  canvas { width:100%; display:block; background:var(--pan); border:1px solid var(--bd); border-radius:8px; }
  .hint { color:var(--mut); font-size:12px; margin:6px 2px 14px; }
  .lab { color:var(--mut); font-size:12px; }
  .channel-list { gap:6px 8px; }
  .electrode-plot { margin-bottom:10px; cursor:grab; border-bottom:4px solid #2d3240; }
  .electrode-plot:hover { border-bottom-color:#4a5163; }
  .electrode-plot.dragging { opacity:.45; }
  button.seg { background:#0d0f15; color:var(--tx); border:1px solid var(--bd); border-radius:6px; padding:4px 10px; cursor:pointer; }
  button.seg.on { background:var(--acc); color:#06121f; border-color:var(--acc); }
  button.sc { background:#0d0f15; color:var(--tx); border:1px solid var(--bd); border-radius:6px; padding:4px 10px; cursor:pointer; }
  button.sc:hover { border-color:var(--acc); }
</style>
</head>
<body>
<header>
  <h1>Esplora registrazione</h1>
  <span class="m" id="meta"></span>
  <span class="m">&larr;/&rarr; un frame &middot; Maiusc+&larr;/&rarr; 1 s &middot; spazio play/pausa</span>
</header>

<div class="wrap">
  <div>
    <video id="vid" controls preload="auto" playsinline width="640" height="480">
      <source src="video_esplora.mp4" type="video/mp4">
      <source src="video.webm" type="video/webm">
      <source src="video.mp4" type="video/mp4">
      Il browser non riesce a riprodurre questo video MP4.
    </video>
    <div class="hint" id="videoError" style="display:none;color:#ff8b8b"></div>
    <div class="hint" id="tempo"></div>
  </div>

  <div class="pan">
    <h2>Bande da mostrare</h2>
    <div class="row" id="preset"></div>

    <h2>Banda su misura</h2>
    <div class="row">
      <label class="ck"><input type="checkbox" id="cm_on"><span class="sw" style="background:#e74c3c"></span>mostra</label>
      <span class="lab">da</span><input type="number" id="cm_lo" value="4" min="0" max="40" step="0.5">
      <span class="lab">a</span><input type="number" id="cm_hi" value="8" min="0" max="40" step="0.5">
      <span class="lab">Hz, regione</span>
      <select id="cm_reg"><option value="frontale">frontale</option><option value="occipitale">occipitale</option><option value="tutti">tutti</option></select>
    </div>

    <h2>Opzioni</h2>
    <div class="row">
      <label class="ck"><input type="checkbox" id="norm" checked>normalizza (× mediana)</label>
      <label class="ck"><input type="checkbox" id="chius" checked>chiusure occhi</label>
      <label class="ck"><input type="checkbox" id="fron" checked>frontale grezzo</label>
    </div>
    <div class="row">
      <span class="lab">finestra:</span>
      <button class="seg" data-f="0">intera</button>
      <button class="seg" data-f="10">10 s</button>
      <button class="seg on" data-f="6">6 s</button>
      <button class="seg" data-f="3">3 s</button>
      <button class="seg" data-f="1">1 s</button>
    </div>

    <h2>Ampiezza (asse verticale)</h2>
    <div class="row">
      <button class="sc" id="sc_auto" title="ogni grafico si adatta da solo alla finestra visibile">automatica</button>
      <span class="lab">fissa a</span><input type="number" id="sc_val" value="200" min="1" step="10">
      <span class="lab">µV</span><button class="sc" id="sc_fissa">applica</button>
      <label class="ck"><input type="checkbox" id="sc_comune">stessa scala per tutti</label>
    </div>
    <div class="row">
      <span class="lab">altezza grafici:</span>
      <select id="sc_alt"><option value="90">bassa</option><option value="130" selected>media</option><option value="200">alta</option><option value="300">molto alta</option></select>
    </div>
    <div class="hint">Sopra un grafico: <b>Ctrl + rotellina</b> = zoom dell'ampiezza, <b>Ctrl + Maiusc + rotellina</b> = sposta su/giù.
      Tasti <b>+</b> / <b>−</b> = zoom di tutti i grafici, <b>0</b> = scala automatica.
      In alto a destra in ogni grafico: l'ampiezza mostrata (µV dal basso all'alto).</div>
    <div class="hint">Clic su un grafico per saltare il video a quel punto. La riga rossa è l'istante del frame.
      <b>Dimensione</b>: trascina il bordo inferiore di un grafico per cambiarne l'altezza; <b>doppio clic</b> su un grafico
      per ingrandirlo (di nuovo doppio clic per tornare com'era). Trascina un grafico per cambiarne la posizione.</div>
  </div>
</div>

<div class="plots">
  <div id="ceWrap">
    <canvas id="cb" height="300"></canvas>
    <canvas id="cf" height="150"></canvas>
  </div>
</div>

<script>
const D = /*__DATI__*/;
const vid = document.getElementById('vid');
vid.addEventListener('error', () => {
  document.getElementById('videoError').textContent =
    'Video non riproducibile nel browser: il file e\u00e8 presente, ma il codec MP4 (mp4v) non \u00e8 supportato. Convertilo in H.264/WebM per visualizzarlo.';
  document.getElementById('videoError').style.display = 'block';
});
document.getElementById('meta').textContent =
  `${D.nome} · ${D.durata}s · EEG = video + ${D.offset_ms} ms`;

const PRESET = [
  {id:'theta', nome:'theta 4-8 (frontale)',  lo:4,  hi:8,  reg:'frontale',   col:'#a06cd5', on:false},
  {id:'alfa',  nome:'alfa 8-12 (occipitale)',lo:8,  hi:12, reg:'occipitale', col:'#4da3ff', on:false},
  {id:'beta',  nome:'beta 13-30 (frontale)', lo:13, hi:30, reg:'frontale',   col:'#2ecc71', on:false},
  {id:'imp',   nome:'indice impegno',        imp:true,                        col:'#e67e22', on:false},
];
const prow = document.getElementById('preset');
PRESET.forEach(p => {
  const l = document.createElement('label'); l.className='ck';
  l.innerHTML = `<input type="checkbox" ${p.on?'checked':''}><span class="sw" style="background:${p.col}"></span>${p.nome}`;
  l.querySelector('input').addEventListener('change', e => { p.on = e.target.checked; costruisciGraficiElettrodi(); });
  prow.appendChild(l);
});

let finestra = 6;
document.querySelectorAll('button.seg').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('button.seg').forEach(x=>x.classList.remove('on'));
  b.classList.add('on'); finestra = parseFloat(b.dataset.f);
}));

let fps = 30;
vid.addEventListener('loadedmetadata', () => {
  if (vid.duration && D.frames_t.length) fps = D.frames_t.length / vid.duration;
});
function frameDi(t) { return Math.max(0, Math.min(D.frames_t.length-1, Math.floor(t * fps + 1e-4))); }
function cursoreT() {
  return D.frames_t[frameDi(vid.currentTime)];
}

function serie(reg, lo, hi) {
  const S = D.spec[reg]; if (!S) return null;
  const f = D.freq;
  const idx = []; for (let i=0;i<f.length;i++) if (f[i]>=lo && f[i]<hi) idx.push(i);
  const v = S.map(riga => { let s=0; for (const i of idx) s+=riga[i]; return s; });
  return v;
}
function mediana(v){ const a=v.filter(x=>isFinite(x)).slice().sort((x,y)=>x-y); return a.length? a[a.length>>1]:1; }

function bandeAttive() {
  const out = [];
  const norm = document.getElementById('norm').checked;
  for (const p of PRESET) {
    if (!p.on) continue;
    let v;
    if (p.imp) {
      const th=serie('frontale',4,8), al=serie('occipitale',8,12), be=serie('frontale',13,30);
      if(!th||!al||!be) continue;
      v = th.map((_,i)=> be[i]/(al[i]+th[i]));
    } else {
      v = serie(p.reg, p.lo, p.hi); if(!v) continue;
    }
    out.push({v: norm? normd(v): v, col:p.col});
  }
  if (document.getElementById('cm_on').checked) {
    const lo=parseFloat(document.getElementById('cm_lo').value);
    const hi=parseFloat(document.getElementById('cm_hi').value);
    const reg=document.getElementById('cm_reg').value;
    let v = serie(reg, Math.min(lo,hi), Math.max(lo,hi));
    if (v) out.push({v: norm? normd(v): v, col:'#e74c3c'});
  }
  return out;
}
function normd(v){ const m=mediana(v)||1; return v.map(x=>x/m); }

function setup(cnv){ const dpr=devicePixelRatio||1; const w=cnv.clientWidth;
  cnv.width=w*dpr; cnv.height=cnv.height; const h=cnv.height;
  const g=cnv.getContext('2d'); g.setTransform(dpr,0,0,1,0,0); return {g,w,h}; }

function finestraT(tc){ if(finestra===0) return [0, D.durata]; return [tc-finestra/2, tc+finestra/2]; }

function disegnaChiusure(g, w, h, t0, t1) {
  if (!document.getElementById('chius').checked) return;
  g.strokeStyle='rgba(120,130,150,.5)'; g.lineWidth=1;
  for (const t of D.chiusure) {
    if (t<t0 || t>t1) continue;
    const x=(t-t0)/(t1-t0)*(w-1);
    g.beginPath(); g.moveTo(x,0); g.lineTo(x,h-18); g.stroke();
  }
}

const scala = {};
const ultimoSpan = {};
function comune() { return document.getElementById('sc_comune').checked; }
function statoScala(nome) {
  const k = (comune() && nome !== 'bande') ? '_eeg' : nome;
  return scala[k] || (scala[k] = {span: null, shift: 0});
}
function medianaRapida(v) {
  const passo = Math.max(1, Math.floor(v.length / 1500));
  const a = []; for (let i = 0; i < v.length; i += passo) a.push(v[i]);
  a.sort((x, y) => x - y); return a.length ? a[a.length >> 1] : 0;
}
function intervalloY(nome, valori) {
  let lo = Infinity, hi = -Infinity;
  for (const v of valori) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (!isFinite(lo) || !isFinite(hi)) return null;
  if (hi - lo < 1) hi = lo + 1;
  const s = statoScala(nome);
  if (s.span === null) { ultimoSpan[nome] = hi - lo; return {lo, hi, auto: true}; }
  const c = medianaRapida(valori) + s.shift;
  return {lo: c - s.span / 2, hi: c + s.span / 2, auto: false};
}
function scriviScala(g, w, testo, auto) {
  g.fillStyle = auto ? '#6a6f7e' : '#4da3ff'; g.font = '11px system-ui';
  const tw = g.measureText(testo).width; g.fillText(testo, w - tw - 50, 14);
}
function nomiGrafici() {
  return [...document.querySelectorAll('.electrode-plot')]
    .filter(c => c.style.display !== 'none').map(c => c.dataset.nome);
}
function zoomY(nome, fattore) {
  const s = statoScala(nome);
  s.span = Math.max(1e-3, (s.span ?? ultimoSpan[nome] ?? 100) * fattore);
}
function spostaY(nome, verso) {
  const s = statoScala(nome);
  if (s.span === null) s.span = ultimoSpan[nome] ?? 100;
  if (nome !== 'bande') s.shift += verso * s.span * 0.1;
}
function attivaZoomY(cnv) {
  if (cnv.dataset.zoomY) return; cnv.dataset.zoomY = '1';
  cnv.addEventListener('wheel', e => {
    if (!e.ctrlKey) return;
    e.preventDefault();
    const d = e.deltaY || e.deltaX;
    if (!d) return;
    const nome = cnv.dataset.nome;
    if (e.shiftKey) spostaY(nome, d > 0 ? -1 : 1);
    else zoomY(nome, d > 0 ? 1.25 : 0.8);
  }, {passive: false});
}
document.getElementById('sc_auto').addEventListener('click', () => {
  for (const k of Object.keys(scala)) delete scala[k];
});
document.getElementById('sc_fissa').addEventListener('click', () => {
  const v = parseFloat(document.getElementById('sc_val').value);
  if (!(v > 0)) return;
  for (const nome of nomiGrafici()) { if (nome === 'bande') continue; const s = statoScala(nome); s.span = v; s.shift = 0; }
});
document.getElementById('sc_comune').addEventListener('change', e => {
  if (e.target.checked) {
    const spans = nomiGrafici().filter(n => n !== 'bande').map(n => (scala[n] && scala[n].span) ?? ultimoSpan[n] ?? 0);
    const m = Math.max(0, ...spans);
    scala._eeg = {span: m > 0 ? m : null, shift: 0};
  } else delete scala._eeg;
});
document.getElementById('sc_alt').addEventListener('change', () => {
  for (const k of Object.keys(altezze)) delete altezze[k];
  costruisciGraficiElettrodi();
});
function altezzaGrafici() { return parseInt(document.getElementById('sc_alt').value, 10) || 130; }

const altezze = {};
const ingranditi = {};
const BORDO = 10;
function altezzaDi(nome) {
  if (altezze[nome]) return altezze[nome];
  if (nome === 'bande') return Math.round(altezzaGrafici() * 2.3);
  return nome === 'frontale' ? Math.round(altezzaGrafici() * 1.15) : altezzaGrafici();
}
let ridim = null;
let appenaRidim = false;
function sulBordo(cnv, e) { const r = cnv.getBoundingClientRect(); return r.bottom - e.clientY <= BORDO; }
function attivaRidimensiona(cnv) {
  if (cnv.dataset.ridim) return; cnv.dataset.ridim = '1';
  cnv.addEventListener('mousemove', e => {
    if (ridim) return;
    const b = sulBordo(cnv, e);
    cnv.style.cursor = b ? 'ns-resize' : '';
    cnv.draggable = !b;
  });
  cnv.addEventListener('mouseleave', () => { if (!ridim) { cnv.style.cursor = ''; cnv.draggable = true; } });
  cnv.addEventListener('mousedown', e => {
    if (!sulBordo(cnv, e)) return;
    e.preventDefault();
    const scala = cnv.height / Math.max(1, cnv.clientHeight);
    ridim = {cnv, nome: cnv.dataset.nome, y0: e.clientY, h0: cnv.height, scala};
    document.body.style.cursor = 'ns-resize';
  });
  cnv.addEventListener('dblclick', e => {
    e.preventDefault();
    const nome = cnv.dataset.nome;
    if (ingranditi[nome] !== undefined) {
      if (ingranditi[nome]) altezze[nome] = ingranditi[nome]; else delete altezze[nome];
      delete ingranditi[nome];
    } else {
      ingranditi[nome] = altezze[nome] || 0;
      const scala = cnv.height / Math.max(1, cnv.clientHeight);
      altezze[nome] = Math.round(innerHeight * 0.75 * scala);
    }
    cnv.height = altezzaDi(nome);
    cnv.scrollIntoView({block: 'nearest', behavior: 'smooth'});
  });
}
addEventListener('mousemove', e => {
  if (!ridim) return;
  const h = Math.round(ridim.h0 + (e.clientY - ridim.y0) * ridim.scala);
  ridim.cnv.height = Math.max(60, Math.min(2000, h));
  altezze[ridim.nome] = ridim.cnv.height;
  delete ingranditi[ridim.nome];
});
addEventListener('mouseup', () => {
  if (!ridim) return;
  ridim.cnv.draggable = true; ridim = null; document.body.style.cursor = '';
  appenaRidim = true; setTimeout(() => { appenaRidim = false; }, 0);
});

function disegnaBande() {
  const cnv=document.getElementById('cb');
  const bande=bandeAttive();
  if (!bande.length) { cnv.style.display='none'; return; }
  cnv.style.display='block'; const {g,w,h}=setup(cnv);
  g.clearRect(0,0,w,h);
  const tc=cursoreT(); const [t0,t1]=finestraT(tc);
  const X=t=> (t-t0)/(t1-t0)*(w-1);
  const norm=document.getElementById('norm').checked;
  let ymax=0; for(const b of bande){ for(let i=0;i<D.tc.length;i++){ if(D.tc[i]>=t0&&D.tc[i]<=t1){ const y=b.v[i]; if(isFinite(y)&&y>ymax)ymax=y; } } }
  ymax = norm? Math.min(Math.max(ymax,1.5),5) : (ymax||1);
  const sb = statoScala('bande');
  if (sb.span === null) ultimoSpan.bande = ymax; else ymax = sb.span;
  const Y=val=> h-24 - Math.min(val,ymax)/ymax*(h-38);
  scriviScala(g, w, 'max ' + (norm ? ymax.toFixed(2) + ' × mediana' : ymax.toExponential(2)) + (sb.span === null ? ' (auto)' : ''), sb.span === null);
  g.strokeStyle='#23262f'; g.fillStyle='#6a6f7e'; g.font='11px system-ui'; g.lineWidth=1;
  for(let s=Math.ceil(t0); s<=t1; s++){ const x=X(s); g.beginPath(); g.moveTo(x,0); g.lineTo(x,h-18); g.stroke();
    g.fillText((s-tc).toFixed(0)+'s', x-7, h-6); }
  if(norm){ g.strokeStyle='#394150'; g.beginPath(); g.moveTo(0,Y(1)); g.lineTo(w,Y(1)); g.stroke(); }
  if(D.gesto){ const a=X(D.gesto[0]), b=X(D.gesto[1]); g.fillStyle='rgba(230,160,40,.10)'; g.fillRect(a,0,b-a,h-18);
    g.fillStyle='#b98528'; g.fillText('gesto', a+3, 12); }
  disegnaChiusure(g,w,h,t0,t1);
  for(const b of bande){ g.strokeStyle=b.col; g.lineWidth=2; g.beginPath(); let primo=true;
    for(let i=0;i<D.tc.length;i++){ const t=D.tc[i]; if(t<t0-1||t>t1+1) continue; const x=X(t), y=Y(b.v[i]);
      if(!isFinite(y)) continue; if(primo){g.moveTo(x,y);primo=false;} else g.lineTo(x,y); } g.stroke(); }
  const xc=X(tc); g.strokeStyle='#ff3b3b'; g.lineWidth=2; g.beginPath(); g.moveTo(xc,0); g.lineTo(xc,h-18); g.stroke();
}

function disegnaFrontale() {
  const cnv=document.getElementById('cf');
  if(!document.getElementById('fron').checked){ cnv.style.display='none'; return; } cnv.style.display='block';
  const {g,w,h}=setup(cnv); g.clearRect(0,0,w,h);
  const tc=cursoreT(); const [t0,t1]=finestraT(tc);
  const X=t=> (t-t0)/(t1-t0)*(w-1);
  const T=D.frontale.t, V=D.frontale.v;
  const sel=[]; for(let i=0;i<T.length;i++) if(T[i]>=t0&&T[i]<=t1) sel.push(i);
  g.fillStyle='#6a6f7e'; g.font='11px system-ui'; g.fillText('frontale (AF3+AF4)/2  µV', 8, 14);
  const r = sel.length>1 ? intervalloY('frontale', sel.map(i=>V[i])) : null;
  if(r){ const {lo,hi}=r; const Y=v=> h-8-(v-lo)/(hi-lo)*(h-22);
    g.save(); g.beginPath(); g.rect(0,0,w,h); g.clip();
    g.strokeStyle='#9aa0ad'; g.lineWidth=1; g.beginPath(); let primo=true;
    for(const i of sel){ const x=X(T[i]), y=Y(V[i]); if(primo){g.moveTo(x,y);primo=false;} else g.lineTo(x,y);} g.stroke();
    g.restore();
    g.fillStyle='#6a6f7e'; g.fillText(hi.toFixed(0), w-42, 14); g.fillText(lo.toFixed(0), w-42, h-6);
    scriviScala(g, w, `${(hi-lo).toFixed(0)} µV${r.auto?' (auto)':''}`, r.auto); }
  disegnaChiusure(g,w,h,t0,t1);
  const xc=X(tc); g.strokeStyle='#ff3b3b'; g.lineWidth=2; g.beginPath(); g.moveTo(xc,0); g.lineTo(xc,h-0); g.stroke();
}

function clicSalta(cnv){ cnv.addEventListener('click', e=>{
  if (appenaRidim || sulBordo(cnv, e)) return;
  const r=cnv.getBoundingClientRect(); const frac=(e.clientX-r.left)/r.width;
  const tc=cursoreT(); const [t0,t1]=finestraT(tc); const t=t0+frac*(t1-t0);
  let best=0,bd=1e9; for(let k=0;k<D.frames_t.length;k++){ const d=Math.abs(D.frames_t[k]-t); if(d<bd){bd=d;best=k;} }
  vaiA((best + 0.5) / fps);
}); }
clicSalta(document.getElementById('cb')); clicSalta(document.getElementById('cf'));

const coloriElettrodi = ['#f39c12','#00d2d3','#e84393','#74b9ff','#55efc4','#ffeaa7','#a29bfe','#fd79a8'];
const erow = document.createElement('div'); erow.className = 'row channel-list';
const eh = document.createElement('h2'); eh.textContent = 'Altri elettrodi';
document.querySelector('.pan').appendChild(eh); document.querySelector('.pan').appendChild(erow);
const elettrodiAttivi = new Set(['AF3','AF4']);
let elettrodiOrdine = ['bande','frontale', ...Object.keys(D.elettrodi)];
Object.keys(D.elettrodi).forEach((nome, i) => {
  const l = document.createElement('label'); l.className = 'ck';
  const col = coloriElettrodi[i % coloriElettrodi.length];
  l.innerHTML = `<input type="checkbox" ${elettrodiAttivi.has(nome)?'checked':''}><span class="sw" style="background:${col}"></span>${nome}`;
  l.querySelector('input').addEventListener('change', e => {
    if (e.target.checked) elettrodiAttivi.add(nome); else elettrodiAttivi.delete(nome);
    costruisciGraficiElettrodi();
  });
  erow.appendChild(l);
});

function costruisciGraficiElettrodi() {
  const wrap=document.getElementById('ceWrap');
  const cb=document.getElementById('cb'), cf=document.getElementById('cf');
  wrap.replaceChildren();
  elettrodiOrdine.filter(nome => {
    if (nome==='bande' || nome==='frontale') return true;
    return elettrodiAttivi.has(nome);
  }).forEach(nome => {
    const cnv = nome==='bande' ? cb : nome==='frontale' ? cf : document.createElement('canvas');
    cnv.className = nome==='bande' ? 'electrode-plot band-plot' :
      nome==='frontale' ? 'electrode-plot frontale-plot' : 'electrode-plot';
    cnv.height = altezzaDi(nome);
    cnv.dataset.nome=nome; cnv.dataset.tipo=nome==='bande' ? 'bande' : nome==='frontale' ? 'frontale' : 'elettrodo';
    cnv.draggable=true; wrap.appendChild(cnv);
    attivaZoomY(cnv); attivaRidimensiona(cnv);
    if (nome!=='bande' && nome!=='frontale') clicSalta(cnv);
    cnv.addEventListener('dragstart', e => { cnv.classList.add('dragging'); e.dataTransfer.setData('text/plain', nome); });
    cnv.addEventListener('dragend', () => cnv.classList.remove('dragging'));
    cnv.addEventListener('dragover', e => e.preventDefault());
    cnv.addEventListener('drop', e => {
      e.preventDefault(); const da=e.dataTransfer.getData('text/plain');
      const ia=elettrodiOrdine.indexOf(da), ib=elettrodiOrdine.indexOf(nome);
      if (ia<0 || ib<0 || ia===ib) return;
      elettrodiOrdine.splice(ia,1); elettrodiOrdine.splice(ib,0,da);
      costruisciGraficiElettrodi();
    });
  });
}
document.getElementById('fron').addEventListener('change', costruisciGraficiElettrodi);
document.getElementById('cm_on').addEventListener('change', costruisciGraficiElettrodi);

function disegnaElettrodi() {
  const tc=cursoreT(); const [t0,t1]=finestraT(tc);
  const T=D.frontale.t;
  document.querySelectorAll('.electrode-plot[data-tipo="elettrodo"]').forEach(cnv => {
    const nome=cnv.dataset.nome; const {g,w,h}=setup(cnv); g.clearRect(0,0,w,h);
    const vis=[]; for(let i=0;i<T.length;i++) if(T[i]>=t0&&T[i]<=t1) vis.push(D.elettrodi[nome][i]);
    const r=intervalloY(nome, vis); if(!r) return;
    const {lo,hi}=r;
    const Y=v=>h-8-(v-lo)/(hi-lo)*(h-22);
    g.fillStyle='#6a6f7e'; g.font='11px system-ui'; g.fillText(nome+' (µV)',8,14);
    g.save(); g.beginPath(); g.rect(0,0,w,h); g.clip();
    g.strokeStyle=coloriElettrodi[Object.keys(D.elettrodi).indexOf(nome)%coloriElettrodi.length];
    g.lineWidth=1.3; g.beginPath(); let primo=true;
    for(let i=0;i<T.length;i++){ if(T[i]<t0||T[i]>t1)continue; const x=(T[i]-t0)/(t1-t0)*(w-1), y=Y(D.elettrodi[nome][i]);
      if(primo){g.moveTo(x,y);primo=false;} else g.lineTo(x,y); } g.stroke();
    g.restore();
    g.fillStyle='#6a6f7e'; g.fillText(hi.toFixed(0),w-42,14); g.fillText(lo.toFixed(0),w-42,h-6);
    scriviScala(g, w, `${(hi-lo).toFixed(0)} µV${r.auto?' (auto)':''}`, r.auto);
    disegnaChiusure(g,w,h,t0,t1);
    const xc=(tc-t0)/(t1-t0)*(w-1); g.strokeStyle='#ff3b3b'; g.lineWidth=2; g.beginPath(); g.moveTo(xc,0); g.lineTo(xc,h); g.stroke();
  });
}
costruisciGraficiElettrodi();

let destinazione = null;
function vaiA(t) {
  destinazione = Math.max(0, Math.min((vid.duration || D.durata) - 1e-3, t));
  if (!vid.seeking) { vid.currentTime = destinazione; destinazione = null; }
}
vid.addEventListener('seeked', () => {
  if (destinazione !== null) { vid.currentTime = destinazione; destinazione = null; }
});
document.querySelectorAll('select').forEach(s => s.addEventListener('change', () => s.blur()));
addEventListener('keydown', e => {
  const el = document.activeElement;
  if (el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' ||
      (el.tagName === 'INPUT' && el.type !== 'checkbox')) return;
  if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
    e.preventDefault();
    if (!vid.paused) vid.pause();
    const verso = e.key === 'ArrowRight' ? 1 : -1;
    const passo = e.shiftKey ? 1.0 : 1 / fps;
    const base = destinazione !== null ? destinazione : vid.currentTime;
    const k = frameDi(base) + verso * Math.round(passo * fps);
    vaiA((k + 0.5) / fps);
  } else if (e.code === 'Space') { e.preventDefault(); vid.paused ? vid.play() : vid.pause(); }
  else if (e.key === '+' || e.key === '=' || e.key === '-' || e.key === '_') {
    e.preventDefault();
    const f = (e.key === '+' || e.key === '=') ? 0.8 : 1.25;
    const nomi = nomiGrafici().filter(n => n !== 'bande');
    if (comune()) { if (nomi.length) zoomY(nomi[0], f); } else nomi.forEach(n => zoomY(n, f));
  } else if (e.key === '0') { e.preventDefault(); for (const k of Object.keys(scala)) delete scala[k]; }
});

function loop(){ const tc=cursoreT();
  document.getElementById('tempo').textContent = `t = ${tc.toFixed(2)} s`;
  disegnaBande(); disegnaFrontale(); disegnaElettrodi(); requestAnimationFrame(loop); }
requestAnimationFrame(loop);
addEventListener('resize', ()=>{ disegnaBande(); disegnaFrontale(); disegnaElettrodi(); });
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="Analisi di una registrazione: rivedi | rapporto | esplora.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("rivedi", help="video + EEG frontale, frame per frame")
    p.add_argument("registrazione", nargs="?", help="cartella (default: l'ultima)")

    p = sub.add_parser("rapporto", help="quanto e' allineata e completa")
    p.add_argument("registrazioni", nargs="*", help="cartelle (default: l'ultima)")
    p.add_argument("--tutte", action="store_true", help="tutte le registrazioni, con tabella finale")

    p = sub.add_parser("esplora", help="interfaccia browser: video + bande/frequenze")
    p.add_argument("registrazione", nargs="?", help="cartella (default: l'ultima)")
    p.add_argument("--porta", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")

    a = ap.parse_args()
    if a.cmd == "rivedi":
        return cmd_rivedi(a)
    if a.cmd == "rapporto":
        return cmd_rapporto(a)
    if a.cmd == "esplora":
        return cmd_esplora(a)
    return 1


if __name__ == "__main__":
    sys.exit(main())
