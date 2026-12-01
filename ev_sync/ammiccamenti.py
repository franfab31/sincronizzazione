"""Blocco 2: ammiccamenti trovati nel VIDEO e confrontati con l'EEG frontale.

VIDEO: un segnale di "apertura" degli occhi per frame (EAR, oppure 1 - chiusura dai blendshapes)
diviso per il valore a occhi aperti. Il valore a occhi aperti e' il 90o percentile mobile su ~10 s
(25/11: con la mediana mobile, durante il gesto - occhi chiusi per ~70% del tempo - la "base"
diventava il valore a occhi chiusi e uscivano eventi falsi). Un evento comincia quando l'apertura
relativa scende sotto `soglia` e finisce quando risale sopra soglia + isteresi x (1 - soglia)
(due soglie: il rumore non fa scattare nulla). Di ogni evento: inizio, minimo, fine (passaggi per
`soglia`, interpolati tra i frame a cavallo), profondita' (1 - minimo).
Breve (< 0,5 s) = AMMICCAMENTO; lunga = chiusura volontaria.

EEG: un ammiccamento fa ruotare l'occhio verso l'alto (fenomeno di Bell) e lascia nei frontali un
picco POSITIVO di ~100-300 uV. Si cercano i picchi positivi della deviazione dalla base locale
(eog_closures.deviazione: mediana mobile su 0,8 s) sopra una soglia adattiva (max(min_uv, k x rumore)).
Questo metodo vede bene gli ammiccamenti ma NON le chiusure lunghe: un gradino piu' lungo di mezza
finestra viene assorbito dalla mediana (25/11: precisione 57% sulle chiusure). Quindi il confronto
riguarda solo gli ammiccamenti; le chiusure lunghe le verifica gia' il rapporto (metodo a pendenza),
e i picchi EEG dentro una chiusura lunga non contano come ammiccamenti persi.

CONFRONTO: l'EEG e' un riferimento INDIPENDENTE dal video (altro sensore, altro principio), ma non
e' una verita' assoluta: vede anche movimenti degli occhi che non sono ammiccamenti, e puo' perdere
ammiccamenti piccoli. Quindi i numeri sono una CONCORDANZA; i disaccordi si guardano a vista
(analizza.py rivedi --t) per capire chi ha sbagliato.
  - un ammiccamento video e' CONFERMATO se c'e' un picco EEG tra inizio - tolleranza e fine + tolleranza;
  - un picco EEG non spiegato da nessun evento video e' un ammiccamento PERSO dal video;
  precisione = confermati / ammiccamenti video; sensibilita' = confermati / (confermati + persi).
Si confrontano solo i tratti in cui ci sono sia il video (con il volto) sia l'EEG.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right, insort
from dataclasses import dataclass

from .closure_counter import _crossing
from .eog_closures import deviazione, rumore_robusto, soglia_adattiva

DURATA_BREVE_S = 0.5     # sotto: ammiccamento; sopra: chiusura
MAX_BUCO_VIDEO_S = 0.1   # un buco piu' lungo nel video (volto perso, frame mancanti) interrompe l'evento
MAX_BUCO_EEG_S = 0.1     # l'EEG si analizza a tratti continui
MARGINE_CHIUSURA_S = 0.5 # i picchi EEG entro questo margine da una chiusura lunga non si contano


@dataclass
class Evento:
    t_inizio: float      # l'apertura scende sotto la soglia [s, tempo EEG]
    t_min: float         # massima chiusura
    t_fine: float        # l'apertura risale sopra la soglia
    profondita: float    # 1 - apertura relativa minima (1 = chiuso del tutto)

    @property
    def durata(self) -> float:
        return self.t_fine - self.t_inizio

    @property
    def breve(self) -> bool:
        return self.durata < DURATA_BREVE_S


def quantile_mobile(v: list[float], half: int, q: float) -> list[float]:
    """Il quantile q di una finestra mobile di +-half valori (ai bordi la finestra si accorcia).
    La finestra resta ordinata: entra un valore, ne esce uno."""
    n = len(v)
    out = []
    win = sorted(v[0:min(n, half + 1)])
    for i in range(n):
        if i > 0:
            if i + half < n:
                insort(win, v[i + half])
            if i - half - 1 >= 0:
                del win[bisect_left(win, v[i - half - 1])]
        out.append(win[min(len(win) - 1, int(q * len(win)))])
    return out


def eventi_video(t: list[float], apertura: list[float | None], soglia: float = 0.6,
                 isteresi: float = 0.5, base_s: float = 10.0, base_q: float = 0.9) -> list[Evento]:
    """Gli eventi di chiusura degli occhi nel video. t: istante di ogni frame; apertura: EAR (o
    simile) di ogni frame, None se il volto non c'e'."""
    idx = [i for i, a in enumerate(apertura) if a is not None and not math.isnan(a)]
    if len(idx) < 10:
        return []
    passi = sorted(t[b] - t[a] for a, b in zip(idx, idx[1:]))
    fps = 1.0 / max(1e-3, passi[len(passi) // 2])
    valori = [apertura[i] for i in idx]
    base = quantile_mobile(valori, max(1, round(base_s * fps / 2)), base_q)
    rel = [v / b if b > 0 else 1.0 for v, b in zip(valori, base)]
    fine_livello = soglia + isteresi * (1.0 - soglia)

    eventi = []
    in_evento = False
    prec = None                      # (t, apertura relativa) del frame valido precedente
    for k, i in enumerate(idx):
        ti, ai = t[i], rel[k]
        if prec is not None and ti - prec[0] > MAX_BUCO_VIDEO_S:
            in_evento = False        # buco nel video: l'evento in corso non e' misurabile, si scarta
            prec = None
        if not in_evento:
            if ai < soglia:
                in_evento = True
                t_in = _crossing(prec[0], prec[1], ti, ai, soglia) if prec and prec[1] >= soglia else ti
                t_min, a_min, t_su = ti, ai, None
        else:
            if ai < a_min:
                t_min, a_min = ti, ai
            if prec[1] < soglia <= ai:
                t_su = _crossing(prec[0], prec[1], ti, ai, soglia)
            elif ai < soglia:
                t_su = None          # si e' richiuso prima di riaprire del tutto
            if ai > fine_livello:
                eventi.append(Evento(t_in, t_min, t_su if t_su is not None else ti, 1.0 - a_min))
                in_evento = False
        prec = (ti, ai)
    return eventi


def tratti(t: list[float], max_buco_s: float) -> list[tuple[int, int]]:
    """I tratti continui [a, b) di una serie di istanti (si spezza dove c'e' un buco)."""
    out, a = [], 0
    for i in range(1, len(t)):
        if t[i] - t[i - 1] > max_buco_s:
            out.append((a, i))
            a = i
    if t:
        out.append((a, len(t)))
    return out


def picchi_eeg(t: list[float], v: list[float], min_uv: float = 80.0, k_rumore: float = 10.0,
               base_s: float = 0.8, min_gap_s: float = 0.2, min_width_s: float = 0.03) -> dict:
    """I picchi POSITIVI della deviazione dalla base locale (ammiccamenti), tratto per tratto.
    Restituisce {"picchi": [(t, ampiezza uV)], "soglia_uv", "rumore_uv"}."""
    buoni = [(a, b) for a, b in zip(t, v) if not (math.isnan(a) or math.isnan(b))]
    t = [a for a, _ in buoni]
    v = [b for _, b in buoni]
    picchi, soglie, rumori = [], [], []
    for a, b in tratti(t, MAX_BUCO_EEG_S):
        if b - a < 256:              # meno di ~1 s: troppo poco per la base locale
            continue
        tt, dev = t[a:b], deviazione(t[a:b], v[a:b], base_s)
        soglia = soglia_adattiva(dev, min_uv, k_rumore)
        soglie.append(soglia)
        rumori.append(rumore_robusto(dev))
        rate = (len(tt) - 1) / (tt[-1] - tt[0])
        min_width = max(1, round(min_width_s * rate))
        i, n = 0, len(dev)
        grezzi = []
        while i < n:
            if dev[i] > soglia:
                start, best, j = i, i, i
                while j < n and dev[j] > 0.5 * soglia:
                    if dev[j] > dev[best]:
                        best = j
                    j += 1
                if j - start >= min_width:
                    grezzi.append((tt[best], dev[best]))
                i = j
            else:
                i += 1
        for tb, amp in grezzi:       # due picchi troppo vicini sono lo stesso evento: il piu' forte
            if picchi and tb - picchi[-1][0] < min_gap_s:
                if amp > picchi[-1][1]:
                    picchi[-1] = (tb, amp)
            else:
                picchi.append((tb, amp))
    return {"picchi": picchi,
            "soglia_uv": sorted(soglie)[len(soglie) // 2] if soglie else None,
            "rumore_uv": sorted(rumori)[len(rumori) // 2] if rumori else None}


def _vicino(serie: list[float], x: float, raggio: float) -> bool:
    """C'e' un elemento della serie ordinata entro +-raggio da x?"""
    return bisect_right(serie, x + raggio) > bisect_left(serie, x - raggio)


def confronta(eventi: list[Evento], picchi: list[tuple[float, float]], t_volto: list[float],
              t_eeg: list[float], tolleranza_s: float = 0.25) -> dict:
    """Concordanza tra ammiccamenti video e picchi EEG (vedi la descrizione del modulo).
    t_volto: istanti dei frame con il volto (ordinati); t_eeg: istanti dei campioni EEG (ordinati)."""
    # solo dove ci sono entrambi i segnali
    ev = [e for e in eventi if _vicino(t_eeg, e.t_inizio - 0.3, 0.05) and _vicino(t_eeg, e.t_fine + 0.3, 0.05)]
    lunghe = [e for e in ev if not e.breve]
    brevi = [e for e in ev if e.breve]
    # i picchi dentro (o a ridosso di) una chiusura lunga non sono ammiccamenti da cercare nel video
    pc = [p for p in picchi if _vicino(t_volto, p[0], MAX_BUCO_VIDEO_S)
          and not any(e.t_inizio - MARGINE_CHIUSURA_S <= p[0] <= e.t_fine + MARGINE_CHIUSURA_S for e in lunghe)]
    tp = [p[0] for p in pc]
    spiegati = [False] * len(pc)
    righe = []
    for e in brevi:
        a = bisect_left(tp, e.t_inizio - tolleranza_s)
        b = bisect_right(tp, e.t_fine + tolleranza_s)
        dentro = list(range(a, b))
        for j in dentro:
            spiegati[j] = True
        vicino = min(dentro, key=lambda j: abs(tp[j] - e.t_min)) if dentro else None
        righe.append({"evento": e, "confermato": bool(dentro),
                      "ritardo_ms": None if vicino is None else (tp[vicino] - e.t_min) * 1e3,
                      "ampiezza_uv": None if vicino is None else pc[vicino][1]})
    persi = [pc[j] for j in range(len(pc)) if not spiegati[j]]
    conf = sum(1 for r in righe if r["confermato"])
    sens = conf / (conf + len(persi)) if conf + len(persi) else None
    prec = conf / len(righe) if righe else None
    rit = sorted(r["ritardo_ms"] for r in righe if r["ritardo_ms"] is not None)
    rit_med = rit[len(rit) // 2] if rit else None
    return {
        "righe": righe,
        "chiusure_lunghe": lunghe,
        "persi": persi,
        "ammiccamenti_video": len(righe),
        "chiusure_escluse": len(lunghe),
        "picchi_eeg": len(pc),
        "confermati": conf,
        "non_confermati": len(righe) - conf,
        "persi_dal_video": len(persi),
        "precisione": prec,
        "sensibilita": sens,
        "f1": (2 * prec * sens / (prec + sens)) if prec and sens else None,
        # ritardo picco EEG - massima chiusura nel video (dice quanto sono allineati)
        "ritardo_ms": None if not rit else {
            "mediana": rit_med, "jitter_mad": 1.4826 * sorted(abs(x - rit_med) for x in rit)[len(rit) // 2]},
    }
