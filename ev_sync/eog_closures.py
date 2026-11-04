from __future__ import annotations

from bisect import bisect_left, insort

from .closure_counter import Closure, _crossing

AF3, AF4 = 0, 13


def frontal(values: list[float]) -> float:
    return (values[AF3] + values[AF4]) / 2.0


CANALI_OCCHI = ("frontale", "AF3", "AF4")


def canali_occhi(campioni: list[list[float]]) -> dict[str, list[float]]:
    return {"frontale": [frontal(c) for c in campioni],
            "AF3": [c[AF3] for c in campioni],
            "AF4": [c[AF4] for c in campioni]}


def percentile(v: list[float], p: float) -> float:
    s = sorted(v)
    return s[min(int(p * len(s)), len(s) - 1)]


def smooth(v: list[float], half: int) -> list[float]:
    out = []
    for i in range(len(v)):
        a, b = max(0, i - half), min(len(v), i + half + 1)
        out.append(sum(v[a:b]) / (b - a))
    return out


def find_closures(t: list[float], v: list[float], smooth_s: float = 0.06, min_uv: float = 50.0,
                  high: float = 0.6, low: float = 0.4, min_closed_s: float = 0.3) -> list[Closure]:
    rate = (len(t) - 1) / (t[-1] - t[0])
    v = smooth(v, round(smooth_s * rate / 2))
    base = percentile(v, 0.1)
    top = percentile(v, 0.9)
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


def _mediana(x: list[float]) -> float:
    s = sorted(x)
    m = len(s) // 2
    return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])


def _baseline_mobile(v: list[float], half: int) -> list[float]:
    n = len(v)
    out = []
    win = sorted(v[0:min(n, half + 1)])
    for i in range(n):
        if i > 0:
            if i + half < n:
                insort(win, v[i + half])
            if i - half - 1 >= 0:
                del win[bisect_left(win, v[i - half - 1])]
        m = len(win)
        out.append(win[m // 2] if m % 2 else 0.5 * (win[m // 2 - 1] + win[m // 2]))
    return out


def deviazione(t: list[float], v: list[float], baseline_s: float = 0.8,
               smooth_s: float = 0.04) -> list[float]:
    if len(t) < 3:
        return []
    rate = (len(t) - 1) / (t[-1] - t[0])
    v = smooth(v, max(1, round(smooth_s * rate / 2)))
    base = _baseline_mobile(v, max(1, round(baseline_s * rate / 2)))
    return [v[i] - base[i] for i in range(len(v))]


def rumore_robusto(dev: list[float]) -> float:
    if not dev:
        return 0.0
    m = _mediana(dev)
    return 1.4826 * _mediana([abs(x - m) for x in dev])


def soglia_adattiva(dev: list[float], min_uv: float = 80.0, k_rumore: float = 10.0) -> float:
    return max(min_uv, k_rumore * rumore_robusto(dev))


def find_eye_peaks(t: list[float], v: list[float], min_uv: float = 80.0, k_rumore: float = 10.0,
                   baseline_s: float = 0.8, min_gap_s: float = 0.20,
                   smooth_s: float = 0.04, min_width_s: float = 0.03) -> list[tuple[float, float]]:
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

    fusi = []
    for tb, amp in grezzi:
        if fusi and tb - fusi[-1][0] < min_gap_s:
            if amp > fusi[-1][1]:
                fusi[-1] = (tb, amp)
        else:
            fusi.append((tb, amp))
    return fusi


def media_mobile(v: list[float], half: int) -> list[float]:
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
    if len(t) < 3:
        return list(v)
    rate = (len(t) - 1) / (t[-1] - t[0])
    half = max(1, round(rate / taglio_hz / 4))
    return media_mobile(media_mobile(v, half), half)


def pendenza(t: list[float], v: list[float], taglio_hz: float = 8.0) -> list[float]:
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
