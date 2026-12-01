"""Verifica di una registrazione gia' fatta: quanto e' allineata, quanto e' completa.

Per ogni chiusura degli occhi vista nel video (colonna ear di frames.csv) si cerca la stessa chiusura
nell'EEG (eeg.csv), sullo stesso canale scelto in calibrazione (info.json: canale_occhi), e si misura
di quanto sono sfasati i due fronti, nel tempo dell'EEG. I fronti si misurano come nella calibrazione:
nel video il punto in cui l'EAR scende piu' ripido, nell'EEG il punto in cui il gradino oculare sale
piu' ripido. Con un allineamento perfetto la differenza e' 0.

Le 4 chiusure del GESTO hanno fissato l'offset (errore ~0 per costruzione): si elencano ma non contano.
Contano le chiusure fatte dopo, in particolare quelle dopo i bip di controllo (controlli.csv,
registra.py --controlli-ogni-min).

Le metriche (r["metriche"]):
  offset   errore residuo EEG - video: mediana degli errori [ms] (0 = offset giusto)
  jitter   dispersione dell'errore attorno alla mediana: 1,4826 x MAD [ms] e 95% di |errore - mediana| [ms]
  deriva   pendenza dell'errore nel tempo [ms/min] e differenza tra l'ultimo e il primo gruppo di bip [ms]
  perdite  EEG: campioni mancanti (salti del contatore) e buco massimo; video: frame persi (salti del
           tempo hardware) e buco massimo; frame con EEG incompleto

Valori anomali: si tengono tutti i punti; e' anomalo un errore che dista dalla mediana piu' di
max(50 ms, 5 x 1,4826 x MAD). Le metriche si danno con e senza anomali. Di solito sono eventi oculari
irregolari (ammiccamenti ravvicinati, riapertura a meta'), non errori della sincronizzazione.
"""
from __future__ import annotations

import csv
import json
import os

from .closure_counter import Closure, ClosureCounter, fronte_ear
from .eog_closures import fronte_eeg, pendenza


def load(folder: str) -> dict:
    """Legge frames.csv, eeg.csv (solo n, t, AF3, AF4) e info.json di una registrazione."""
    with open(os.path.join(folder, "frames.csv")) as fh:
        frames = list(csv.DictReader(fh))
    with open(os.path.join(folder, "eeg.csv")) as fh:
        lettore = csv.reader(fh)
        intestazione = next(lettore)
        i_af3, i_af4 = intestazione.index("AF3"), intestazione.index("AF4")
        f = lambda x: float(x) if x != "" else float("nan")  # noqa: E731
        eeg = [(int(r[0]), f(r[1]), f(r[i_af3]), f(r[i_af4])) for r in lettore]
        eeg.sort(key=lambda r: r[0])   # per n: i campioni arrivati in ritardo sono scritti piu' in basso
    with open(os.path.join(folder, "info.json")) as fh:
        info = json.load(fh)
    return {
        "t_frame": [float(r["t_eeg"]) for r in frames],   # istante di ogni frame, nel tempo EEG
        "ear": [float(r["ear"]) if r.get("ear") else None for r in frames],
        "completo": [r["completo"] == "1" for r in frames],
        "fase": [r.get("fase", "registrazione") for r in frames],
        "n": [r[0] for r in eeg],
        "t_eeg": [r[1] for r in eeg],
        "occhi": [(r[2] + r[3]) / 2.0 for r in eeg],
        "AF3": [r[2] for r in eeg],
        "AF4": [r[3] for r in eeg],
        "info": info,
    }

def video_closures(t: list[float], ear: list[float | None], min_closed_s: float = 0.25) -> list[Closure]:
    """Tutte le chiusure degli occhi (non solo il gesto) viste dall'EAR."""
    cc = ClosureCounter(n_required=10 ** 9, min_closed_s=min_closed_s, max_closed_s=5.0, max_gap_s=1e9)
    for ti, e in zip(t, ear):
        cc.push(ti, e)
    return cc.closures


def fronte_eeg_vicino(t_video: float, t_eeg: list[float], d: list[float],
                      max_shift_s: float = 0.25, min_pendenza: float = 500.0, segno: int = +1) -> float | None:
    """Il fronte EEG (massima pendenza in salita) che corrisponde alla chiusura video all'istante
    t_video (gia' nel tempo dell'EEG), cercato entro +-max_shift_s; None se non c'e' un fronte
    netto. La finestra e' larga apposta: se lo scostamento calibrato fosse sbagliato di 100-200 ms,
    il rapporto lo deve vedere, non nascondere."""
    f = fronte_eeg(t_eeg, d, t_video - max_shift_s, t_video + max_shift_s, segno)
    if f is None or f[1] < min_pendenza:
        return None
    return f[0]


def percentile(v: list[float], p: float) -> float:
    s = sorted(v)
    return s[min(int(p * len(s)), len(s) - 1)] if s else float("nan")


def jitter(v: list[float]) -> dict | None:
    """Dispersione attorno alla mediana: 1.4826 x MAD (stima robusta della deviazione standard)
    e il 95% di |x - mediana|."""
    if len(v) < 2:
        return None
    m = percentile(v, 0.5)
    dev = [abs(x - m) for x in v]
    return {"mad_ms": 1.4826 * percentile(dev, 0.5), "p95_ms": percentile(dev, 0.95)}


def frame_persi(t: list[float]) -> dict:
    """Frame persi dalla camera, dai salti del tempo dei frame: un passo di k periodi = k-1 persi."""
    passi = [b - a for a, b in zip(t, t[1:])]
    if not passi:
        return {"persi": 0, "percentuale": 0.0, "periodo_ms": None}
    periodo = percentile(passi, 0.5)
    persi = sum(round(p / periodo) - 1 for p in passi if p > 1.5 * periodo)
    return {"persi": persi, "percentuale": 100.0 * persi / (len(t) + persi), "periodo_ms": periodo * 1e3}


def _riassunto(v: list[float], tolerance_ms: float) -> dict | None:
    if not v:
        return None
    j = jitter(v)
    return {"n": len(v), "mediana": percentile(v, 0.5), "jitter_ms": None if j is None else j["mad_ms"],
            "mediana_assoluta": percentile([abs(x) for x in v], 0.5),
            "p95_assoluto": percentile([abs(x) for x in v], 0.95),
            "max_assoluto": max(abs(x) for x in v),
            "dentro_tolleranza": sum(1 for x in v if abs(x) <= tolerance_ms) / len(v)}


def isolata(c: Closure, eventi: list[Closure], margine_s: float = 0.8) -> bool:
    """True se nessun altro movimento degli occhi (anche un ammiccamento brevissimo) comincia nei
    margine_s prima della chiusura c o dopo la sua riapertura."""
    for b in eventi:
        if abs(b.t_close - c.t_close) < 0.05:          # e' la chiusura stessa
            continue
        if c.t_close - margine_s <= b.t_close <= c.t_open + margine_s:
            return False
    return True


def anomali(errori: list[float]) -> tuple[float, list[bool]]:
    """Soglia e, per ogni errore, se e' anomalo: |errore - mediana| > max(50 ms, 5 x 1.4826 x MAD)."""
    if len(errori) < 5:
        return float("inf"), [False] * len(errori)
    m = percentile(errori, 0.5)
    j = jitter(errori)
    soglia = max(50.0, 5 * j["mad_ms"])
    return soglia, [abs(x - m) > soglia for x in errori]



def analyze(folder: str, tolerance_ms: float = 100.0) -> dict:
    """Il rapporto di una registrazione, come dizionario (si salva anche in rapporto.json)."""
    d = load(folder)
    t_frame, t_eeg, n = d["t_frame"], d["t_eeg"], d["n"]
    usato = d["info"].get("offset_ms")
    r = {"cartella": os.path.abspath(folder), "offset_ms": usato, "tolleranza_ms": tolerance_ms,
         "interrotta": d["info"].get("interrotta", False), "perdita": d["info"].get("perdita")}

    # ---- i dati: quanti, quanto lunghi, quanto completi
    r["frame"] = len(t_frame)
    r["frame_gesto"] = d["fase"].count("calibrazione")
    r["durata_s"] = t_frame[-1] - t_frame[0] if t_frame else 0.0
    r["frame_incompleti"] = sum(1 for x in d["completo"] if not x)
    passi = [b - a for a, b in zip(t_frame, t_frame[1:])]
    r["buco_video_max_ms"] = max(passi) * 1e3 if passi else 0.0
    r["campioni_eeg"] = len(n)
    r["campioni_eeg_mancanti"] = sum(b - a - 1 for a, b in zip(n, n[1:]) if b > a + 1)
    r["buco_eeg_max_ms"] = max((b - a for a, b in zip(t_eeg, t_eeg[1:])), default=0.0) * 1e3
    t_reg = [t for t, f in zip(t_frame, d["fase"]) if f == "registrazione"]   # il gesto ha un buco prima dell'AVVIO
    r["frame_persi_camera"] = frame_persi(t_reg)

    # ---- l'allineamento: ogni chiusura del video confrontata con l'EEG
    righe = []
    canale = d["info"].get("canale_occhi") or "frontale"
    segnale = {"frontale": d["occhi"], "AF3": d["AF3"], "AF4": d["AF4"]}.get(canale, d["occhi"])
    r["canale"] = canale
    dv = pendenza(t_eeg, segnale) if len(t_eeg) >= 10 else []
    t_gesto = [t for t, f in zip(t_frame, d["fase"]) if f == "calibrazione"]
    fine_gesto = max(t_gesto) if t_gesto else None
    eventi = video_closures(t_frame, d["ear"], min_closed_s=0.0)   # anche gli ammiccamenti brevissimi
    for c in video_closures(t_frame, d["ear"]):
        tv = fronte_ear(t_frame, d["ear"], c.t_close, -1) or c.t_close
        tp = fronte_eeg_vicino(tv, t_eeg, dv) if dv else None
        righe.append({"t_s": c.t_close - t_frame[0], "t_eeg": c.t_close, "durata_s": c.duration,
                      "chiusura_ms": None if tp is None else (tp - tv) * 1e3,
                      "gesto": fine_gesto is not None and c.t_close <= fine_gesto,
                      "isolata": isolata(c, eventi), "anomala": False})
    r["chiusure"] = righe
    controlli = [x for x in righe if not x["gesto"]]     # solo queste verificano l'allineamento
    r["chiusure_video"] = len(controlli)
    trovate = [x for x in controlli if x["chiusura_ms"] is not None]
    r["chiusure_trovate_eeg"] = len(trovate)
    errori = [x["chiusura_ms"] for x in trovate]
    r["deriva_ms_al_minuto"] = None
    if errori:
        r["errore_ms"] = {"mediana": percentile(errori, 0.5),
                          "p95_assoluto": percentile([abs(x) for x in errori], 0.95),
                          "max_assoluto": max(abs(x) for x in errori)}
        r["dentro_tolleranza"] = sum(1 for x in errori if abs(x) <= tolerance_ms) / len(errori)
        # deriva: l'errore cresce col tempo? retta ai minimi quadrati, in ms al minuto
        pt = [(x["t_s"], x["chiusura_ms"]) for x in trovate]
        if len(pt) >= 3 and pt[-1][0] - pt[0][0] > 10:
            mx = sum(p[0] for p in pt) / len(pt)
            my = sum(p[1] for p in pt) / len(pt)
            sxx = sum((p[0] - mx) ** 2 for p in pt)
            b = sum((p[0] - mx) * (p[1] - my) for p in pt) / sxx
            resid = sum((p[1] - my - b * (p[0] - mx)) ** 2 for p in pt) / (len(pt) - 2)
            r["deriva_ms_al_minuto"] = b * 60
            r["deriva_incertezza_ms_al_minuto"] = (resid / sxx) ** 0.5 * 60

    # ---- i bip di controllo: la chiusura fatta dopo ogni bip, per gruppo
    r["controlli"] = None
    p_contr = os.path.join(folder, "controlli.csv")
    if os.path.exists(p_contr) and usato is not None:
        with open(p_contr) as fh:
            bip = [(b["gruppo"], float(b["t_bip"]) + usato / 1e3) for b in csv.DictReader(fh)]  # nel tempo EEG
        gruppi = {}
        for gruppo, tb in bip:
            g = gruppi.setdefault(gruppo, {"bip": 0, "chiusure": [], "t_s": []})
            g["bip"] += 1
            for x in controlli:
                if tb <= x["t_eeg"] <= tb + 2.5:          # la chiusura fatta dopo questo bip
                    g["t_s"].append(x["t_s"])
                    if x["chiusura_ms"] is not None:
                        g["chiusure"].append(x["chiusura_ms"])
                    break
        r["controlli"] = {k: {"bip": g["bip"], "trovate": len(g["t_s"]),
                              "t_s": percentile(g["t_s"], 0.5) if g["t_s"] else None,
                              "chiusure": _riassunto(g["chiusure"], tolerance_ms)}
                          for k, g in gruppi.items()}

    # ---- valori anomali: si segnalano e si danno le metriche anche senza di loro
    soglia_anom, flag = anomali(errori)
    for x, a in zip(trovate, flag):
        x["anomala"] = a
    puliti = [x["chiusura_ms"] for x, a in zip(trovate, flag) if not a]
    r["anomali"] = {"soglia_ms": soglia_anom,
                    "chiusure": [{"t_s": x["t_s"], "errore_ms": x["chiusura_ms"]}
                                 for x, a in zip(trovate, flag) if a]}
    jp = jitter(puliti)
    r["metriche_senza_anomali"] = ({
        "punti_di_controllo": len(puliti),
        "offset_residuo_ms": percentile(puliti, 0.5),
        "jitter_mad_ms": None if jp is None else jp["mad_ms"],
        "jitter_p95_ms": None if jp is None else jp["p95_ms"],
        "max_assoluto_ms": max(abs(x) for x in puliti),
        "dentro_tolleranza": sum(1 for x in puliti if abs(x) <= tolerance_ms) / len(puliti),
    } if puliti else None)

    # ---- le metriche, in un posto solo
    e = r.get("errore_ms") or {}
    tot_eeg = r["campioni_eeg"] + r["campioni_eeg_mancanti"]
    j = jitter(errori)
    r["metriche"] = {
        "punti_di_controllo": len(errori),
        "offset_residuo_ms": e.get("mediana"),
        "jitter_mad_ms": None if j is None else j["mad_ms"],
        "jitter_p95_ms": None if j is None else j["p95_ms"],
        "deriva_ms_al_minuto": r.get("deriva_ms_al_minuto"),
        "deriva_tra_gruppi_ms": deriva_gruppi(r.get("controlli") or {}),
        "eeg_persi_percentuale": 100.0 * r["campioni_eeg_mancanti"] / max(1, tot_eeg),
        "buco_eeg_max_ms": r["buco_eeg_max_ms"],
        "frame_persi_camera": r["frame_persi_camera"]["persi"],
        "frame_persi_percentuale": r["frame_persi_camera"]["percentuale"],
        "buco_video_max_ms": r["buco_video_max_ms"],
        "frame_eeg_incompleto": r["frame_incompleti"],
    }
    r["esito"] = esito(r)
    return r


def deriva_gruppi(contr: dict) -> float | None:
    """Con i gruppi periodici (--controlli-ogni-min): mediana dell'ultimo gruppo meno quella del primo."""
    g = sorted((v["t_s"], v["chiusure"]["mediana"]) for v in contr.values()
               if v.get("chiusure") and v.get("t_s") is not None)
    return g[-1][1] - g[0][1] if len(g) >= 2 else None


def esito(r: dict) -> str:
    """Una riga di giudizio: OK, ATTENZIONE (con i motivi) o NON VERIFICABILE."""
    if not r.get("errore_ms"):
        return "NON VERIFICABILE: nessuna chiusura degli occhi trovata sia nel video sia nell'EEG"
    problemi = []
    if r["errore_ms"]["max_assoluto"] > r["tolleranza_ms"]:
        problemi.append(f"errore massimo oltre {r['tolleranza_ms']:.0f} ms")
    mancanti = r["campioni_eeg_mancanti"] / max(1, r["campioni_eeg"] + r["campioni_eeg_mancanti"])
    if mancanti > 0.02 or r["buco_eeg_max_ms"] > 100:
        problemi.append(f"EEG mancante ({mancanti * 100:.1f}%, buco massimo {r['buco_eeg_max_ms']:.0f} ms)")
    fp = r.get("frame_persi_camera") or {}
    if fp.get("percentuale", 0.0) > 2.0:
        problemi.append(f"{fp['persi']} frame persi dalla camera ({fp['percentuale']:.1f}%)")
    if r["frame_incompleti"] > 0.02 * r["frame"]:
        problemi.append(f"{r['frame_incompleti']} frame con EEG incompleto")
    deriva = r.get("deriva_ms_al_minuto")
    if deriva is not None:
        sicura = abs(deriva) > 3 * r["deriva_incertezza_ms_al_minuto"]   # non e' solo rumore
        conta = abs(deriva) * r["durata_s"] / 60 > 10                      # sposta l'errore di oltre 10 ms
        if sicura and conta:
            problemi.append(f"deriva di {deriva:+.1f} ms al minuto")
    return "OK" if not problemi else "ATTENZIONE: " + ", ".join(problemi)
