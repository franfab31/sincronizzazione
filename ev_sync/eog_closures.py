"""EEG: i movimenti degli occhi visti dai canali frontali (AF3 e AF4).

Chiudere gli occhi lascia nei frontali un GRADINO grande (+300/+400 uV: l'occhio ruota verso l'alto),
riaprirli un gradino opposto. L'istante del fronte e' il punto di MASSIMA PENDENZA del segnale
filtrato passa-basso: e' stabile tra una chiusura e l'altra e non dipende da una soglia di ampiezza
(pendenza() e fronte_eeg(): usati dalla calibrazione e dal rapporto).

Gli ammiccamenti sono invece transitori brevi: si toglie la base locale (mediana mobile) e si
guardano i picchi della deviazione, con una soglia adattiva al rumore della sessione
(deviazione(), rumore_robusto(), soglia_adattiva(): usati da ammiccamenti.py).
Lo stream di EmotivPRO e' grezzo e accoppiato in DC (offset ~4100-4400 uV con deriva lenta).
"""
from __future__ import annotations

from bisect import bisect_left, insort

from .types import EPOC_CHANNELS

AF3, AF4 = EPOC_CHANNELS.index("AF3"), EPOC_CHANNELS.index("AF4")
CANALI_OCCHI = ("frontale", "AF3", "AF4")   # i segnali tra cui la calibrazione sceglie


def canali_occhi(campioni: list[list[float]]) -> dict[str, list[float]]:
    """Dai campioni (14 canali ciascuno) i tre segnali degli occhi: frontale (media), AF3, AF4.
    Se un elettrodo ha un cattivo contatto, la media si sporca: per questo si tengono anche separati."""
    return {"frontale": [(c[AF3] + c[AF4]) / 2.0 for c in campioni],
            "AF3": [c[AF3] for c in campioni],
            "AF4": [c[AF4] for c in campioni]}


# ============================================================ fronti delle chiusure (pendenza)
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


# ============================================================ transitori (ammiccamenti)
def _mediana(x: list[float]) -> float:
    s = sorted(x)
    m = len(s) // 2
    return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])


def _baseline_mobile(v: list[float], half: int) -> list[float]:
    """Linea di base locale: mediana mobile su +-half campioni (ai bordi la finestra si accorcia).
    La mediana ignora i transitori brevi, quindi la base resta sul livello di riposo anche durante
    i picchi. La finestra e' tenuta ordinata e fatta scorrere (un valore entra, uno esce)."""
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
    v = media_mobile(v, max(1, round(smooth_s * rate / 2)))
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
    segnale e' piu' rumoroso (sale da sola sui segnali sporchi)."""
    return max(min_uv, k_rumore * rumore_robusto(dev))
