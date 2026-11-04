from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import threading
import time

import numpy as np
from pylsl import StreamInlet, resolve_byprop

QUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, QUI)

from ev_sync.clock import local_clock
from ev_sync.eeg_source import channel_labels

NOMI = ["AF3", "AF4", "O1", "O2", "COUNTER"]


def indice_di(labels, nome):
    bassi = [l.lower() for l in labels]
    return bassi.index(nome.lower()) if nome.lower() in bassi else -1


def main() -> int:
    ap = argparse.ArgumentParser(description="Registra l'EEG degli occhi durante chiusure guidate a schermo.")
    ap.add_argument("--stream", default="EEG", help="tipo dello stream LSL")
    ap.add_argument("--chiusure", type=int, default=4, help="quante chiusure")
    ap.add_argument("--chiuso", type=float, default=3.0, help="secondi da tenere gli occhi chiusi")
    ap.add_argument("--aperto", type=float, default=2.0, help="secondi a occhi aperti tra una e l'altra")
    ap.add_argument("--base", type=float, default=5.0, help="secondi iniziali a occhi aperti")
    ap.add_argument("--out", default=os.path.join(QUI, "diagnostica"), help="cartella del CSV")
    a = ap.parse_args()

    streams = resolve_byprop("type", a.stream, timeout=8.0)
    if not streams:
        print(f"nessuno stream di tipo '{a.stream}': il caschetto trasmette?")
        return 1
    inlet = StreamInlet(streams[0])
    labels = channel_labels(inlet.info(timeout=5.0))
    idx = {n: indice_di(labels, n) for n in NOMI}
    if idx["AF3"] < 0 or idx["AF4"] < 0:
        print(f"mancano AF3/AF4 nelle etichette: {labels}")
        return 1
    print(f"stream '{streams[0].name()}' — AF3 col {idx['AF3']}, AF4 col {idx['AF4']}, "
          f"O1 col {idx['O1']}, O2 col {idx['O2']}")


    stato = {"fase": "aperto", "stop": False}
    righe = []
    lock = threading.Lock()

    def lettore():
        inlet.open_stream(timeout=5.0)
        while not stato["stop"]:
            campioni, _ = inlet.pull_chunk(timeout=0.2, max_samples=256)
            now = local_clock()
            with lock:
                fase = stato["fase"]
                for v in campioni:
                    af3, af4 = v[idx["AF3"]], v[idx["AF4"]]
                    o1 = v[idx["O1"]] if idx["O1"] >= 0 else 0.0
                    o2 = v[idx["O2"]] if idx["O2"] >= 0 else 0.0
                    righe.append((now, af3, af4, (af3 + af4) / 2.0, o1, o2, fase))

    th = threading.Thread(target=lettore, daemon=True)
    th.start()
    time.sleep(0.5)

    print("\n" + "=" * 60)
    print(f"Chiuderai gli occhi {a.chiusure} volte, tenendoli chiusi {a.chiuso:g} secondi.")
    print("Quando vedi 'CHIUDI ORA', chiudi e CONTA nella testa fino a")
    print(f"{a.chiuso:g} (circa {a.chiuso:g} secondi), poi RIAPRI da solo.")
    print("=" * 60)

    t0 = local_clock()
    print("\nOCCHI APERTI: guarda avanti e stai fermo (base)...")
    time.sleep(a.base)

    confini = []
    for k in range(1, a.chiusure + 1):
        print(f"\n--- chiusura {k}/{a.chiusure} ---")
        for c in (3, 2, 1):
            print(f"   chiudi tra {c}...", flush=True)
            time.sleep(1.0)
        with lock:
            stato["fase"] = "chiuso"
        t_close = local_clock() - t0
        print(f"   >>> CHIUDI ORA e conta fino a {a.chiuso:g}, poi riapri <<<", flush=True)
        time.sleep(a.chiuso)
        with lock:
            stato["fase"] = "aperto"
        t_open = local_clock() - t0
        confini.append((t_close, t_open))
        print(f"   (riapri adesso) tieni gli occhi aperti {a.aperto:g}s", flush=True)
        time.sleep(a.aperto)

    stato["stop"] = True
    th.join(timeout=2.0)
    print("\nfine registrazione.")
    if len(righe) < 50:
        print("pochissimi campioni: lo stream trasmetteva?")
        return 1


    os.makedirs(a.out, exist_ok=True)
    nome_csv = os.path.join(a.out, time.strftime("occhi_%Y%m%d_%H%M%S.csv"))
    with open(nome_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "AF3", "AF4", "frontal", "O1", "O2", "fase"])
        w.writerows(righe)
    print(f"salvato: {nome_csv}  ({len(righe)} campioni)")


    arr = np.array([(r[0] - t0, r[3]) for r in righe])
    tt, ff = arr[:, 0], arr[:, 1]
    base_mask = (tt >= 1.0) & (tt < a.base)
    base_med = float(np.median(ff[base_mask])) if base_mask.any() else float(np.median(ff))
    print(f"\nlivello base (occhi aperti): {base_med:.1f} uV")
    print("(reazione umana ~0,3-0,5 s dopo il 'CHIUDI ORA': le finestre ne tengono conto)")
    print(f"{'chiusura':>9} {'plateau (uV)':>13} {'picco chiusura':>15} {'picco apertura':>15}")
    for k, (t_close, t_open) in enumerate(confini, 1):
        plateau_mask = (tt >= t_close + 0.8) & (tt < t_open)
        plateau = float(np.median(ff[plateau_mask]) - base_med) if plateau_mask.any() else float("nan")
        pc_mask = (tt >= t_close) & (tt < t_close + 1.0)
        pa_mask = (tt >= t_open) & (tt < t_open + 1.0)
        picco_c = float(np.max(np.abs(ff[pc_mask] - base_med))) if pc_mask.any() else float("nan")
        picco_a = float(np.max(np.abs(ff[pa_mask] - base_med))) if pa_mask.any() else float("nan")
        print(f"{k:>9} {plateau:>13.1f} {picco_c:>15.1f} {picco_a:>15.1f}")

    p10, p90 = float(np.percentile(ff, 10)), float(np.percentile(ff, 90))
    print(f"\nescursione 10-90 percentile su tutto: {p90 - p10:.1f} uV "
          f"(find_closures oggi richiede >= 50 uV: {'OK' if p90 - p10 >= 50 else 'TROPPO POCO'})")
    print("plateau = quanto resta spostato il segnale durante la chiusura (se ~0, il filtro lo toglie);")
    print("picco = scatto al momento di chiudere/aprire (se grande, conviene rilevare i fronti).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
