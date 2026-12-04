"""Controllo del caschetto prima di registrare.

Cerca gli stream LSL, ascolta quello EEG per qualche secondo e dice:
  - nome, frequenza dichiarata e canali dello stream (servono COUNTER e i 14 canali dell'EPOC X);
  - la frequenza misurata e quanti campioni arrivano insieme (a blocchi o uno alla volta);
  - il contatore: valore minimo e massimo e di quanto avanza (EPOC X: da 0 a 255, di 1 alla volta);
  - il livello e il rumore dei canali frontali AF3/AF4 (quelli che vedono gli occhi).

    python apps/controlla_caschetto.py              # 10 secondi
    python apps/controlla_caschetto.py --secondi 30
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pylsl import StreamInlet, resolve_streams  # noqa: E402

from ev_sync.clock import local_clock  # noqa: E402
from ev_sync.eeg_source import channel_labels  # noqa: E402
from ev_sync.packet_timer import PacketTimerConfig  # noqa: E402
from ev_sync.types import EPOC_CHANNELS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Controllo dello stream LSL del caschetto.")
    ap.add_argument("--secondi", type=float, default=10.0, help="quanto ascoltare")
    arg = ap.parse_args()

    # ---- 1) quali stream ci sono
    print("cerco gli stream LSL (3 s)...")
    tutti = resolve_streams(wait_time=3.0)
    if not tutti:
        print("NESSUNO stream LSL: il caschetto (o EmotivPRO con LSL attivo) non sta trasmettendo")
        return 1
    for s in tutti:
        print(f"  - '{s.name()}'  tipo {s.type()}  {s.channel_count()} canali  {s.nominal_srate():g} Hz"
              f"  id '{s.source_id()}'")
    eeg = [s for s in tutti if s.type() == "EEG"]
    if not eeg:
        print("nessuno stream di tipo 'EEG': in EmotivPRO, Lab Streaming Layer -> Data stream = EEG")
        return 1
    info = eeg[0]

    # ---- 2) i canali (la descrizione completa si legge dall'inlet)
    inlet = StreamInlet(info)
    labels = channel_labels(inlet.info(timeout=5.0))
    print(f"\nstream scelto: '{info.name()}'")
    print(f"canali ({len(labels)}): {', '.join(labels) if labels else '(nessuna etichetta)'}")
    bassi = [l.lower() for l in labels]

    def indice(nome: str) -> int:
        n = nome.lower()
        return bassi.index(n) if n in bassi else -1

    mancanti = [c for c in EPOC_CHANNELS + ["COUNTER"] if indice(c) < 0]
    if not labels:
        print("ATTENZIONE: nessuna etichetta: registra.py assumera' canali 0-13 e contatore nell'ultima colonna")
        i_counter = info.channel_count() - 1
        i_af3, i_af4 = 0, 13
    elif mancanti:
        print(f"PROBLEMA: mancano {mancanti}: registra.py non puo' usare questo stream")
        return 1
    else:
        print("ok: ci sono COUNTER e i 14 canali dell'EPOC X")
        i_counter, i_af3, i_af4 = indice("COUNTER"), indice("AF3"), indice("AF4")

    # ---- 3) ascolto
    print(f"\nascolto per {arg.secondi:g} s...")
    inlet.open_stream(timeout=5.0)
    contatori, arrivi, frontali = [], [], []
    fine = local_clock() + arg.secondi
    while local_clock() < fine:
        v, ts = inlet.pull_sample(timeout=1.0)
        if not v:
            continue
        arrivi.append(local_clock())
        contatori.append(int(v[i_counter]))
        frontali.append((v[i_af3] + v[i_af4]) / 2)
    if len(contatori) < 10:
        print("PROBLEMA: arrivano pochissimi campioni")
        return 1

    durata = arrivi[-1] - arrivi[0]
    print(f"campioni ricevuti: {len(contatori)} in {durata:.1f} s -> {len(contatori) / durata:.1f} Hz "
          f"(dichiarati {info.nominal_srate():g})")
    # a blocchi? quanti campioni arrivano entro 1 ms dal precedente
    insieme = sum(1 for a, b in zip(arrivi, arrivi[1:]) if b - a < 0.001)
    print(f"arrivano insieme al precedente: {insieme * 100 / len(arrivi):.0f}% dei campioni "
          f"({'a blocchi' if insieme > len(arrivi) / 2 else 'quasi uno alla volta'})")

    # ---- 4) il contatore
    lo, hi = min(contatori), max(contatori)
    passi = Counter(b - a for a, b in zip(contatori, contatori[1:]))
    ricomincia = sum(n for p, n in passi.items() if p < 0)
    print(f"\ncontatore: da {lo} a {hi}; ricomincia da capo {ricomincia} volte")
    print("passi piu' frequenti:", ", ".join(f"{p:+d} ({n} volte)" for p, n in passi.most_common(4)))
    if passi.most_common(1)[0][0] != 1:
        print("ATTENZIONE: il contatore non avanza di 1 a ogni campione: va capito prima di registrare")
    elif ricomincia == 0:
        print("il contatore non ha mai ricominciato: ascolta piu' a lungo (--secondi 30)")
    elif hi + 1 != PacketTimerConfig.modulus:
        print(f"ATTENZIONE: il contatore va da 0 a {hi}, il programma si aspetta 0-{PacketTimerConfig.modulus - 1}: "
              "cambia modulus in ev_sync/packet_timer.py")
    else:
        print(f"contatore come atteso (0-{hi})")

    # ---- 5) i canali frontali
    s = sorted(frontali)
    med = s[len(s) // 2]
    diff = sorted(abs(b - a) for a, b in zip(frontali, frontali[1:]))
    print(f"\nAF3/AF4: livello medio {med:.0f} uV, variazione tipica tra due campioni {diff[len(diff) // 2]:.1f} uV")
    print("chiudendo gli occhi per un secondo, il livello dovrebbe salire di decine o centinaia di uV")
    return 0


if __name__ == "__main__":
    sys.exit(main())
