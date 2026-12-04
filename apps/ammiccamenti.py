"""Ammiccamenti dal video, confrontati con l'EEG frontale come riferimento.

Lavora sulle registrazioni gia' fatte (niente camera ne' caschetto). Per ogni registrazione:
  1. trova gli eventi di chiusura degli occhi nel video (ammiccamenti < 0,5 s e chiusure lunghe;
     si valutano solo gli ammiccamenti: le chiusure lunghe le verifica il rapporto);
  2. trova gli ammiccamenti nell'EEG frontale (picchi positivi, canale della calibrazione);
  3. confronta: quanti eventi video sono confermati dall'EEG (precisione), quanti ammiccamenti
     dell'EEG il video ha trovato (sensibilita'), e il ritardo picco EEG - massima chiusura video.
Dettagli e limiti in ev_sync/ammiccamenti.py. Salva ammiccamenti.csv e ammiccamenti.json nella cartella.

    python apps/ammiccamenti.py                         # l'ultima registrazione
    python apps/ammiccamenti.py registrazioni/20261123_102647
    python apps/ammiccamenti.py --tutte                 # tutte, con una tabella finale
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ev_sync.ammiccamenti import confronta, eventi_video, picchi_eeg  # noqa: E402
from ev_sync.cartelle import da_analizzare  # noqa: E402
from ev_sync.report import load  # noqa: E402

SOGLIA = 0.7          # evento quando l'EAR scende sotto 0,7 x il valore a occhi aperti
TOLLERANZA_S = 0.25   # margine attorno all'evento video per trovare il picco EEG
MIN_UV = 80.0         # soglia minima dei picchi EEG [uV]
DISACCORDI_MOSTRATI = 8


def pc(x) -> str:
    return "  --" if x is None else f"{100 * x:4.0f}%"


def analizza(cartella: str) -> dict:
    d = load(cartella)
    t_frame = d["t_frame"]
    apertura = d["ear"]
    canale = d["info"].get("canale_occhi") or "frontale"
    v_eeg = {"frontale": d["occhi"], "AF3": d["AF3"], "AF4": d["AF4"]}.get(canale, d["occhi"])
    t_eeg = d["t_eeg"]

    eeg = picchi_eeg(t_eeg, v_eeg, min_uv=MIN_UV)
    t_volto = sorted(t for t, a in zip(t_frame, apertura) if a is not None)
    t_eeg_ok = sorted(t for t in t_eeg if t == t)
    eventi = eventi_video(t_frame, apertura, soglia=SOGLIA)
    c = confronta(eventi, eeg["picchi"], t_volto, t_eeg_ok, TOLLERANZA_S)

    # frequenza degli ammiccamenti nella registrazione (non nel gesto)
    t_reg = [t for t, f, a in zip(t_frame, d["fase"], apertura) if f == "registrazione" and a is not None]
    minuti = (t_reg[-1] - t_reg[0]) / 60.0 if len(t_reg) > 1 else 0.0
    brevi_reg = sum(1 for e in eventi if e.breve and t_reg and t_reg[0] <= e.t_inizio <= t_reg[-1])

    # su file: un evento per riga, con l'esito del confronto
    t0 = t_frame[0]
    with open(os.path.join(cartella, "ammiccamenti.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "t_inizio", "t_min", "t_fine", "durata_ms", "profondita", "tipo",
                    "confermato_eeg", "ritardo_eeg_ms", "ampiezza_eeg_uv"])
        tutte = c["righe"] + [{"evento": e, "confermato": None, "ritardo_ms": None, "ampiezza_uv": None}
                              for e in c["chiusure_lunghe"]]
        for r in sorted(tutte, key=lambda x: x["evento"].t_inizio):
            e = r["evento"]
            w.writerow([f"{e.t_inizio - t0:.3f}", f"{e.t_inizio:.6f}", f"{e.t_min:.6f}", f"{e.t_fine:.6f}",
                        f"{e.durata * 1e3:.0f}", f"{e.profondita:.3f}", "ammiccamento" if e.breve else "chiusura",
                        "" if r["confermato"] is None else int(r["confermato"]),
                        "" if r["ritardo_ms"] is None else f"{r['ritardo_ms']:.1f}",
                        "" if r["ampiezza_uv"] is None else f"{r['ampiezza_uv']:.0f}"])

    r = {k: v for k, v in c.items() if k not in ("righe", "persi", "chiusure_lunghe")}
    r.update({"cartella": os.path.abspath(cartella), "soglia": SOGLIA,
              "tolleranza_s": TOLLERANZA_S, "canale_eeg": canale, "eeg_soglia_uv": eeg["soglia_uv"],
              "eeg_rumore_uv": eeg["rumore_uv"], "minuti_registrazione": minuti,
              "ammiccamenti_al_minuto": brevi_reg / minuti if minuti > 0 else None,
              "non_confermati_t_s": [x["evento"].t_min - t0 for x in c["righe"] if not x["confermato"]],
              "persi_dal_video_t_s": [p[0] - t0 for p in c["persi"]]})
    with open(os.path.join(cartella, "ammiccamenti.json"), "w") as fh:
        json.dump(r, fh, indent=2)
    stampa(r)
    return r


def stampa(r: dict) -> None:
    print(f"\n{r['cartella']}")
    if r["eeg_soglia_uv"] is None:
        print("  EEG troppo corto o assente: niente confronto")
        return
    print(f"  video: soglia {r['soglia']:g} x EAR a occhi aperti; "
          f"EEG: canale {r['canale_eeg']}, soglia {r['eeg_soglia_uv']:.0f} uV (rumore {r['eeg_rumore_uv']:.1f} uV)")
    am = r["ammiccamenti_al_minuto"]
    print(f"  ammiccamenti nel video {r['ammiccamenti_video']} ({'--' if am is None else f'{am:.1f}'} al minuto in "
          f"registrazione); chiusure lunghe {r['chiusure_escluse']} (escluse: le verifica il rapporto)")
    print(f"  picchi nell'EEG {r['picchi_eeg']}")
    print(f"  CONCORDANZA  confermati dall'EEG {r['confermati']}/{r['ammiccamenti_video']} (precisione {pc(r['precisione'])}); "
          f"ammiccamenti EEG trovati dal video {r['confermati']}/{r['confermati'] + r['persi_dal_video']} "
          f"(sensibilita' {pc(r['sensibilita'])}); F1 {pc(r['f1'])}")
    rit = r["ritardo_ms"]
    if rit:
        print(f"  RITARDO picco EEG - massima chiusura video: mediana {rit['mediana']:+.0f} ms, "
              f"jitter {rit['jitter_mad']:.0f} ms")
    nc, pe = r["non_confermati_t_s"], r["persi_dal_video_t_s"]
    if nc:
        print("  da guardare - nel video ma non nell'EEG (rivedi --t): "
              + ", ".join(f"{x:.1f}" for x in nc[:DISACCORDI_MOSTRATI]) + (" ..." if len(nc) > DISACCORDI_MOSTRATI else ""))
    if pe:
        print("  da guardare - nell'EEG ma non nel video (rivedi --t): "
              + ", ".join(f"{x:.1f}" for x in pe[:DISACCORDI_MOSTRATI]) + (" ..." if len(pe) > DISACCORDI_MOSTRATI else ""))


def tabella(risultati: list[dict]) -> None:
    print("\nregistrazione        amm./min  ammicc.  precisione  sensibilita'   F1   ritardo [ms]")
    for r in risultati:
        rit = "--" if not r["ritardo_ms"] else f"{r['ritardo_ms']['mediana']:+.0f}"
        am = "--" if r["ammiccamenti_al_minuto"] is None else f"{r['ammiccamenti_al_minuto']:5.1f}"
        print(f"{os.path.basename(r['cartella']):<20} {am:>8}  {r['ammiccamenti_video']:6d}"
              f"      {pc(r['precisione'])}        {pc(r['sensibilita'])}   {pc(r['f1'])}   {rit}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Ammiccamenti dal video, confrontati con l'EEG.")
    ap.add_argument("cartelle", nargs="*", help="cartelle delle registrazioni (default: l'ultima)")
    ap.add_argument("--tutte", action="store_true", help="tutte le registrazioni, con una tabella finale")
    arg = ap.parse_args()
    cartelle = da_analizzare(arg.cartelle, arg.tutte)
    if not cartelle:
        print("nessuna registrazione trovata")
        return 1
    risultati = []
    for c in cartelle:
        try:
            risultati.append(analizza(c))
        except FileNotFoundError as e:
            print(f"\n{c}: {e}")
    if len(risultati) > 1:
        tabella(risultati)
    return 0


if __name__ == "__main__":
    sys.exit(main())
