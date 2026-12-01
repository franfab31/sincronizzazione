"""EEG: i movimenti degli occhi visti dai canali frontali (AF3 e AF4).

versione_3 (02/11) — metodo a PENDENZA, usato per la calibrazione e per il rapporto.
Chiudere gli occhi lascia nei frontali un GRADINO grande (+300/+400 uV, l'occhio ruota verso l'alto),
riaprirli un gradino opposto (-250 uV). L'istante del fronte e' il punto di MASSIMA PENDENZA del
segnale filtrato passa-basso: e' stabile tra una chiusura e l'altra (+-15-25 ms) e non dipende
da una soglia di ampiezza. Vedi pendenza() e fronte_eeg() in fondo al file.

Il metodo a TRANSITORI (versione_2, qui sotto) resta per la prova contatto (ammiccamenti brevi):
per le chiusure del gesto era inaffidabile, perche' la mediana mobile cancella il gradino e lascia
un picco piccolo (90-170 uV, a ridosso della soglia) in un punto che cambia ogni volta.

versione_2 — metodo a TRANSITORI.
Lo stream EEG di EmotivPRO e' grezzo e accoppiato in DC (offset ~4100-4400 uV con deriva lenta).
Su questa deriva una chiusura degli occhi non lascia un livello sostenuto affidabile; quello che
spicca sono i transitori veloci dei movimenti oculari (ammiccamenti, chiusure, riaperture).
Quindi si toglie la base locale (mediana mobile) e si cercano i picchi della deviazione, con una
soglia adattiva al rumore della sessione.

Dato di riferimento affidabile (caschetto ben calibrato): tests/dati/ammiccamenti_2s_lsl_test.csv,
rumore di fondo ~7,5 uV, ammiccamenti 250-330 uV. Le conclusioni tratte dai dati precedenti
(caschetto mal calibrato) sono provvisorie.

Resta disponibile find_closures (il metodo a plateau di versione_1) per confronto.
"""
from __future__ import annotations

from bisect import bisect_left, insort

from .closure_counter import Closure, _crossing

AF3, AF4 = 0, 13  # posizione dei due canali frontali nei 14 canali dell'EPOC X


def frontal(values: list[float]) -> float:
    """Il segnale degli occhi: media di AF3 e AF4 [microvolt]."""
    return (values[AF3] + values[AF4]) / 2.0


CANALI_OCCHI = ("frontale", "AF3", "AF4")   # i canali tra cui la calibrazione sceglie


def canali_occhi(campioni: list[list[float]]) -> dict[str, list[float]]:
    """Dai campioni (14 canali ciascuno) i tre segnali degli occhi: frontale (media), AF3, AF4.
    Se un elettrodo ha un cattivo contatto, la media si sporca: per questo si tengono anche separati."""
    return {"frontale": [frontal(c) for c in campioni],
            "AF3": [c[AF3] for c in campioni],
            "AF4": [c[AF4] for c in campioni]}


def percentile(v: list[float], p: float) -> float:
    """Il valore sotto cui sta la frazione p dei dati (p = 0,5: la mediana)."""
    s = sorted(v)
    return s[min(int(p * len(s)), len(s) - 1)]


def smooth(v: list[float], half: int) -> list[float]:
    """Media mobile centrata: ogni valore diventa la media dei 'half' vicini a sinistra e a destra."""
    out = []
    for i in range(len(v)):
        a, b = max(0, i - half), min(len(v), i + half + 1)
        out.append(sum(v[a:b]) / (b - a))
    return out


# ============================================================ metodo a PLATEAU (come versione_1)
def find_closures(t: list[float], v: list[float], smooth_s: float = 0.06, min_uv: float = 50.0,
                  high: float = 0.6, low: float = 0.4, min_closed_s: float = 0.3) -> list[Closure]:
    """Le chiusure degli occhi come LIVELLO sostenuto (buono per il finto caschetto, non per
    lo stream filtrato di EmotivPRO). Tenuto per confronto; v2 usa find_reopen_peaks."""
    rate = (len(t) - 1) / (t[-1] - t[0])
    v = smooth(v, round(smooth_s * rate / 2))
    base = percentile(v, 0.1)    # occhi aperti
    top = percentile(v, 0.9)     # occhi chiusi
    if top - base < min_uv:
        return []
    a = [(x - base) / (top - base) for x in v]

    closures = []
    closed = False
    t_mid = t[0]
    t_close = 0.0
    for i in range(1, len(a)):
        if (a[i - 1] < 0.5) != (a[i] < 0.5):
            t_mid = _crossing(t[i - 1], a[i - 1], t[i], a[i], 0.5)
        if not closed and a[i] > high:
            closed = True
            t_close = t_mid
        elif closed and a[i] < low:
            closed = False
            if t_mid - t_close >= min_closed_s:
                closures.append(Closure(t_close, t_mid))
    return closures


# ============================================================ metodo a PICCO (versione_2)
def _mediana(x: list[float]) -> float:
    s = sorted(x)
    m = len(s) // 2
    return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])


def _baseline_mobile(v: list[float], half: int) -> list[float]:
    """Linea di base locale: mediana mobile su una finestra di +-half campioni (ai bordi la
    finestra si accorcia). La mediana ignora i transitori brevi, quindi la base resta sul livello
    di riposo anche durante i picchi. La finestra e' tenuta ordinata e fatta scorrere (un valore
    entra, uno esce): molto piu' veloce che riordinarla a ogni campione, stesso risultato."""
    n = len(v)
    out = []
    win = sorted(v[0:min(n, half + 1)])          # finestra del campione 0: [0, half]
    for i in range(n):
        if i > 0:
            if i + half < n:
                insort(win, v[i + half])          # entra il nuovo a destra
            if i - half - 1 >= 0:
                del win[bisect_left(win, v[i - half - 1])]   # esce il vecchio a sinistra
        m = len(win)
        out.append(win[m // 2] if m % 2 else 0.5 * (win[m // 2 - 1] + win[m // 2]))
    return out


def deviazione(t: list[float], v: list[float], baseline_s: float = 0.8,
               smooth_s: float = 0.04) -> list[float]:
    """Il segnale meno la sua base locale (mediana mobile di baseline_s), dopo una leggera
    lisciatura: toglie offset DC e deriva lenta, resta la parte veloce (i transitori oculari)."""
    if len(t) < 3:
        return []
    rate = (len(t) - 1) / (t[-1] - t[0])
    v = smooth(v, max(1, round(smooth_s * rate / 2)))
    base = _baseline_mobile(v, max(1, round(baseline_s * rate / 2)))
    return [v[i] - base[i] for i in range(len(v))]


def rumore_robusto(dev: list[float]) -> float:
    """Il rumore di fondo della deviazione [uV], stimato con la MAD (x 1,4826): i transitori
    oculari, che sono pochi e brevi, non la gonfiano."""
    if not dev:
        return 0.0
    m = _mediana(dev)
    return 1.4826 * _mediana([abs(x - m) for x in dev])


def soglia_adattiva(dev: list[float], min_uv: float = 80.0, k_rumore: float = 10.0) -> float:
    """La soglia dei transitori: almeno min_uv, ma k_rumore volte il rumore di fondo se il
    segnale e' piu' rumoroso. Su segnale pulito (rumore ~7,5 uV, ammiccamenti 250-330 uV nel
    file di riferimento) resta min_uv; su segnale sporco sale da sola e tiene fuori la 'foresta'."""
    return max(min_uv, k_rumore * rumore_robusto(dev))


def find_eye_peaks(t: list[float], v: list[float], min_uv: float = 80.0, k_rumore: float = 10.0,
                   baseline_s: float = 0.8, min_gap_s: float = 0.20,
                   smooth_s: float = 0.04, min_width_s: float = 0.03) -> list[tuple[float, float]]:
    """I transitori oculari forti nel frontale (ammiccamenti, chiusure, riaperture), come
    (istante_del_picco, ampiezza), dal piu' vecchio al piu' nuovo. Si cerca |segnale - base
    locale| oltre la soglia adattiva (min_uv o k_rumore x rumore, il maggiore) per almeno
    min_width_s. Due picchi piu' vicini di min_gap_s sono lo stesso evento: si tiene il piu' forte.
    Insensibile al segno."""
    if len(t) < 3:
        return []
    rate = (len(t) - 1) / (t[-1] - t[0])
    dev = deviazione(t, v, baseline_s, smooth_s)
    soglia = soglia_adattiva(dev, min_uv, k_rumore)
    min_width = max(1, round(min_width_s * rate))

    grezzi = []
    soglia_bassa = soglia * 0.5
    i, n = 0, len(dev)
    while i < n:
        if abs(dev[i]) > soglia:
            start, best, j = i, i, i
            while j < n and abs(dev[j]) > soglia_bassa:
                if abs(dev[j]) > abs(dev[best]):
                    best = j
                j += 1
            if (j - start) >= min_width:
                grezzi.append((t[best], abs(dev[best])))
            i = j
        else:
            i += 1

    fusi = []   # fonde picchi troppo vicini (stesso evento): tiene il piu' forte
    for tb, amp in grezzi:
        if fusi and tb - fusi[-1][0] < min_gap_s:
            if amp > fusi[-1][1]:
                fusi[-1] = (tb, amp)
        else:
            fusi.append((tb, amp))
    return fusi


# ============================================================ metodo a PENDENZA (versione_3)
def media_mobile(v: list[float], half: int) -> list[float]:
    """Media mobile centrata su +-half campioni (ai bordi la finestra si accorcia). Usa le somme
    cumulate, quindi costa uguale qualunque sia half."""
    n = len(v)
    cum = [0.0]
    for x in v:
        cum.append(cum[-1] + x)
    out = []
    for i in range(n):
        a, b = max(0, i - half), min(n, i + half + 1)
        out.append((cum[b] - cum[a]) / (b - a))
    return out


def passa_basso(t: list[float], v: list[float], taglio_hz: float = 8.0) -> list[float]:
    """Filtro passa-basso semplice: due medie mobili di fila (lunghe circa 1/(2 x taglio_hz)).
    Toglie il rumore veloce e lascia la forma del gradino oculare. Simmetrico: non sposta i fronti."""
    if len(t) < 3:
        return list(v)
    rate = (len(t) - 1) / (t[-1] - t[0])
    half = max(1, round(rate / taglio_hz / 4))
    return media_mobile(media_mobile(v, half), half)


def pendenza(t: list[float], v: list[float], taglio_hz: float = 8.0) -> list[float]:
    """La pendenza del segnale filtrato [uV/s], campione per campione (differenza centrata).
    Il gradino della chiusura e' una pendenza POSITIVA forte, quello della riapertura NEGATIVA."""
    n = len(t)
    if n < 3:
        return [0.0] * n
    f = passa_basso(t, v, taglio_hz)
    d = [0.0] * n
    for i in range(n):
        a, b = max(0, i - 1), min(n - 1, i + 1)
        d[i] = (f[b] - f[a]) / (t[b] - t[a]) if t[b] > t[a] else 0.0
    return d


def fronte_eeg(t: list[float], d: list[float], da: float, a: float,
               segno: int = +1) -> tuple[float, float] | None:
    """Il fronte EEG nella finestra [da, a]: l'istante di massima pendenza col segno atteso
    (+1 chiusura, -1 riapertura), raffinato con una parabola sui tre campioni attorno al massimo.
    Restituisce (istante, pendenza [uV/s, positiva]) o None se la finestra e' vuota o il massimo
    cade sul bordo (vuol dire che il vero fronte e' fuori dalla finestra)."""
    i0, i1 = bisect_left(t, da), bisect_left(t, a)
    if i1 - i0 < 3:
        return None
    best = max(range(i0, i1), key=lambda i: segno * d[i])
    if best == i0 or best == i1 - 1:
        return None
    y0, y1, y2 = segno * d[best - 1], segno * d[best], segno * d[best + 1]
    den = y0 - 2 * y1 + y2
    spost = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    passo = (t[best + 1] - t[best - 1]) / 2
    return t[best] + spost * passo, y1
