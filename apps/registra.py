from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import deque

import cv2

QUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, QUI)

from ev_sync.aligner import Aligner
from ev_sync.calibration import calibrate
from ev_sync.clock import local_clock
from ev_sync.clock_mapper import ClockMapper
from ev_sync.closure_counter import ClosureCounter
from ev_sync.eeg_source import EegSource
from ev_sync.eog_closures import canali_occhi, deviazione, find_eye_peaks, frontal, rumore_robusto
from ev_sync.eye_state import EyeState
from ev_sync.orbbec_source import OrbbecSource
from ev_sync.sounds import bip
from ev_sync.types import EPOC_CHANNELS, Phase
from ev_sync.writer import Writer

VERDE, GIALLO, ROSSO, BIANCO = (0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 255, 255)
PRIMA_DEL_GESTO_S = 1.0
ATTESA_VERIFICA_S = 1.0
TENUTA_BIP_S = 1.8
CONTATTO_AMMICCAMENTI = 2
CONTATTO_PROVA_S = 12.0
CONTATTO_OGNI_S = 0.5
RUMORE_ALTO_UV = 30.0
EEG_IN_MEMORIA_S = 90.0
EAR_IN_MEMORIA = 3000


def argomenti():
    ap = argparse.ArgumentParser(description="Registrazione Orbbec + EEG (EPOC X) allineati.")
    ap.add_argument("--stream", default="EEG", help="tipo dello stream LSL del caschetto")
    ap.add_argument("--modulo", type=int, default=256,
                    help="il contatore del caschetto va da 0 a modulo-1 (l'EPOC X e' 256; "
                         "verificalo con controlla_caschetto.py)")
    ap.add_argument("--cartella", default=os.path.join(QUI, "registrazioni"), help="dove salvare")
    ap.add_argument("--senza-gesto", action="store_true", help="non salvare i frame del gesto")
    ap.add_argument("--contatto", action="store_true",
                    help="prova contatto (2 ammiccamenti) prima del gesto; di default non si fa "
                         "(il contatto si controlla prima con EmotivPRO)")
    return ap.parse_args()


def scrivi(img, testo, riga, colore=BIANCO, scala=0.7):
    cv2.putText(img, testo, (10, 30 + 32 * riga), cv2.FONT_HERSHEY_SIMPLEX, scala, colore, 2)


class Sessione:

    def __init__(self, arg):
        self.arg = arg


        self.eeg = EegSource(stream_type=arg.stream, modulus=arg.modulo, buffer_s=EEG_IN_MEMORIA_S)
        print(f"caschetto: '{self.eeg.name}' ({self.eeg.nominal_hz:g} Hz)")
        self.occhi = EyeState(os.path.join(QUI, "models", "face_landmarker.task"))
        self.cam = OrbbecSource(640, 480, 30.0)
        if not self.cam.open():
            raise RuntimeError("Orbbec non trovata (collegata? un altro programma la sta usando?)")
        print(f"camera: {self.cam.name()} ({self.cam.fps():g} fps)")
        self.mapper = ClockMapper()
        self.contatore = ClosureCounter()


        self.fase = Phase.WARM_UP
        self.t_inizio = 0.0
        self.t_pronto = None
        self.gesto = None
        self.t_verifica = None
        self.cal = None
        self.t_avvio = None
        self.allineatore = None
        self.writer = None
        self.primo_registrato = None
        self.immagini = {}
        self.ears = {}
        self.ultimo_n = -1
        self.attese = []
        self.prima = deque(maxlen=600)
        self.ear_prima = deque(maxlen=EAR_IN_MEMORIA)

        self.contatto_ok = not arg.contatto
        self.t_contatto = None
        self.t_ultimo_controllo = 0.0
        self.contatto_info = ""
        self.contatto_rumore = None
        self.contatto_ampiezza = None

        self.era_chiuso = False
        self.bip_fatto = False
        self.conteggio_prima = 0


        _logdir = os.path.join(QUI, "diagnostica")
        os.makedirs(_logdir, exist_ok=True)
        self._log_f = open(os.path.join(_logdir, time.strftime("grezzo_%Y%m%d_%H%M%S.csv")), "w", newline="")
        self._log = csv.writer(self._log_f)
        self._log.writerow(["n", "et", "arrival", "ts_lsl"] + EPOC_CHANNELS + ["frontal"])
        self._log_n = -1
        print(f"log grezzo: {self._log_f.name}")


    def esegui(self) -> None:
        self.eeg.start()
        self.t_inizio = local_clock()
        print("ASSESTAMENTO: guarda la camera a occhi aperti. ESC per uscire.")
        while True:
            f = self.cam.read()
            if f is None:
                break
            if not self._un_frame(f):
                break
        self._chiudi()

    def _un_frame(self, f) -> bool:

        self.mapper.observe(f.t_camera, f.t_arrival)
        t = self.mapper.map(f.t_camera)
        m = self.occhi.measure(f.img, t)
        ear = m.ear if m is not None else None
        gesto = self.contatore.push(t, ear)
        chiusi = self.contatore.is_closed()
        adesso = local_clock()
        self._log_grezzo()


        if self.fase != Phase.ACQUISITION:
            self.ear_prima.append((t, ear))
        if not self.arg.senza_gesto and self.fase != Phase.ACQUISITION:
            ok, jpg = cv2.imencode(".jpg", f.img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            self.prima.append((f.id, t, jpg, ear))


        if (self.fase == Phase.WARM_UP and not self.contatto_ok and self.eeg.stable()
                and self.contatore.baseline() is not None):
            self._controlla_contatto(adesso)
        self._aiuto_gesto(t, chiusi, gesto)
        self._cambia_fase(t, adesso, gesto)
        if self.t_verifica is not None and adesso >= self.t_verifica:
            self._verifica_nell_eeg(t, adesso, f)
        if self.fase == Phase.ACQUISITION:
            self._registra(f, t, ear, adesso)


        self._disegna(f.img, adesso, m is None)
        cv2.imshow("registra", f.img)
        return cv2.waitKey(1) != 27


    def _log_grezzo(self) -> None:
        nuovi = self.eeg.since(self._log_n)
        for smp in nuovi:
            self._log.writerow([smp.n, f"{self.eeg.label(smp.n):.6f}", f"{smp.arrival:.6f}",
                                f"{smp.ts_lsl:.6f}"] + [f"{x:.3f}" for x in smp.values]
                               + [f"{frontal(smp.values):.3f}"])
        if nuovi:
            self._log_n = nuovi[-1].n
            self._log_f.flush()

    def _aiuto_gesto(self, t, chiusi, gesto) -> None:
        c = self.contatore
        if self.fase == Phase.CALIBRATION and self.t_verifica is None:
            if chiusi and not self.bip_fatto and t - c.closed_since() >= TENUTA_BIP_S:
                bip()
                self.bip_fatto = True
            if self.era_chiuso and not chiusi:
                durata = c.opened_at() - c.closed_since()
                if 0.2 <= durata < c.min_closed_s:
                    print(f"chiusura troppo breve ({durata:.2f} s): tieni chiusi gli occhi fino al bip")
                elif durata > c.max_closed_s:
                    print(f"chiusura troppo lunga ({durata:.1f} s): conteggio azzerato")
            if c.count() < self.conteggio_prima and not gesto and c.count() == 0 \
                    and not (self.era_chiuso and not chiusi):
                print(f"conteggio azzerato: pausa tra due chiusure oltre {c.max_gap_s:.0f} s")
        if not chiusi:
            self.bip_fatto = False
        self.era_chiuso = chiusi
        self.conteggio_prima = c.count()

    def _controlla_contatto(self, adesso) -> None:
        if self.t_contatto is None:
            self.t_contatto = adesso
            print(f"PROVA CONTATTO: ammicca {CONTATTO_AMMICCAMENTI} volte, deciso, guardando la camera")
            bip(600, 150)
            return
        if adesso - self.t_ultimo_controllo < CONTATTO_OGNI_S:
            return
        self.t_ultimo_controllo = adesso
        sel = []
        for s in reversed(self.eeg.snapshot()):
            et = self.eeg.label(s.n)
            if et < self.t_contatto - 1.0:
                break
            sel.append((et, frontal(s.values)))
        sel.reverse()
        if len(sel) < 64:
            return
        t = [et for et, _ in sel]
        v = [x for _, x in sel]
        rumore = rumore_robusto(deviazione(t, v))
        picchi = [(p, a) for p, a in find_eye_peaks(t, v) if p >= self.t_contatto]
        self.contatto_info = f"ammiccamenti visti {len(picchi)}/{CONTATTO_AMMICCAMENTI}, rumore {rumore:.0f} uV"
        if len(picchi) >= CONTATTO_AMMICCAMENTI:
            amp = sorted(a for _, a in picchi)[len(picchi) // 2]
            self.contatto_ok = True
            self.contatto_rumore, self.contatto_ampiezza = rumore, amp
            print(f"contatto frontale OK: {len(picchi)} ammiccamenti visti nell'EEG "
                  f"(ampiezza tipica {amp:.0f} uV, rumore di fondo {rumore:.1f} uV)")
            if rumore > RUMORE_ALTO_UV:
                print(f"  attenzione: rumore alto ({rumore:.0f} uV, riferimento buono ~7,5): "
                      f"la calibrazione potrebbe faticare")
            return
        if adesso - self.t_contatto > CONTATTO_PROVA_S:
            print(f"CONTATTO? In {CONTATTO_PROVA_S:.0f} s non vedo ammiccamenti nell'EEG frontale "
                  f"(picchi {len(picchi)}, rumore {rumore:.1f} uV). Controlla AF3/AF4 (feltrini umidi, "
                  f"aderenza) e ammicca di nuovo.")
            self.t_contatto = adesso
            bip(600, 150)

    def _cambia_fase(self, t, adesso, gesto) -> None:
        if (self.fase == Phase.WARM_UP and self.eeg.stable() and self.contatore.baseline() is not None
                and self.contatto_ok):
            self.fase = Phase.CALIBRATION
            self.t_pronto = adesso
            self.contatore.reset_sequence(t)
            print(f"PRONTO dopo {adesso - self.t_inizio:.1f} s: chiudi e riapri gli occhi 4 volte")
            bip(800, 300)
        if gesto:
            if self.fase == Phase.CALIBRATION and self.t_verifica is None:
                self.gesto = gesto
                self.t_verifica = adesso + ATTESA_VERIFICA_S
                print(f"gesto visto nel video ({(adesso - gesto[-1].t_open) * 1e3:.0f} ms dopo la 4a "
                      f"riapertura), lo cerco nell'EEG...")
            elif self.fase == Phase.WARM_UP:
                print("gesto ignorato: non ancora pronto")

    def _verifica_nell_eeg(self, t, adesso, f) -> None:
        self.t_verifica = None
        campioni = self.eeg.snapshot()
        da = self.gesto[0].t_close - 1.0
        a = self.gesto[-1].t_open + 1.0
        sel = [(self.eeg.label(s.n), s) for s in campioni]
        sel = [(et, s) for et, s in sel if da <= et <= a]
        if not sel or sel[0][0] > da + 0.5:
            print("  attenzione: l'EEG in memoria non copre tutto il gesto (gesto troppo lungo?)")
        ears = [(te, e) for te, e in self.ear_prima if da <= te <= a]


        _dir = os.path.join(QUI, "diagnostica")
        os.makedirs(_dir, exist_ok=True)
        _ora = time.strftime("%Y%m%d_%H%M%S")
        _dbg = os.path.join(_dir, f"verifica_{_ora}.csv")
        with open(_dbg, "w", newline="", encoding="utf-8") as _fh:
            _fh.write("# gesto_video_close_open: "
                      + ";".join(f"{c.t_close:.6f},{c.t_open:.6f}" for c in self.gesto) + "\n")
            _w = csv.writer(_fh)
            _w.writerow(["et"] + EPOC_CHANNELS + ["frontal"])
            for _et, _s in sel:
                _w.writerow([f"{_et:.6f}"] + [f"{_x:.3f}" for _x in _s.values]
                            + [f"{frontal(_s.values):.3f}"])
        with open(os.path.join(_dir, f"verifica_{_ora}_ear.csv"), "w", newline="", encoding="utf-8") as _fh:
            _w = csv.writer(_fh)
            _w.writerow(["t", "ear"])
            for _t, _e in ears:
                _w.writerow([f"{_t:.6f}", "" if _e is None else f"{_e:.4f}"])
        print(f"  [diagnosi] tratto verifica ({len(sel)} campioni, {len(ears)} frame) salvato in {_dbg}")

        prova = calibrate(self.gesto, [te for te, _ in ears], [e for _, e in ears],
                          [et for et, _ in sel], canali_occhi([s.values for _, s in sel]))
        for nome, rit in prova.per_canale.items():
            scelto = "  <- scelto" if nome == prova.canale else ""
            print(f"  {nome:<8} ritardi chiusure (ms): "
                  + " ".join("  --" if r is None else f"{r * 1e3:4.0f}" for r in rit) + scelto)
        if not prova.ok:
            print(f"calibrazione fallita: {prova.motivo}. Ripeti il gesto "
                  "(chiusure nette, testa ferma; se si ripete controlla il contatto di AF3/AF4).")
            self.gesto = None
            self.contatore.reset_sequence(t)
            return
        self.cal = prova
        self._avvia_registrazione(adesso, f)

    def _avvia_registrazione(self, adesso, f) -> None:
        cal = self.cal
        self.fase = Phase.ACQUISITION
        self.t_avvio = adesso
        print(f"AVVIO: EEG = video + {cal.offset * 1e3:.1f} ms (canale {cal.canale}, "
              f"chiusure d'accordo entro {cal.spread * 1e3:.1f} ms)")
        print("  ritardi chiusure (ms):", " ".join(f"{d * 1e3:.0f}" for d in cal.diffs))
        print("  ritardi riaperture (ms, solo informazione):",
              " ".join("--" if d is None else f"{d * 1e3:.0f}" for d in cal.riaperture))
        self.allineatore = Aligner(cal.offset, self.eeg.rate_hz())
        cartella = os.path.join(self.arg.cartella, time.strftime("%Y%m%d_%H%M%S"))
        altezza, larghezza = f.img.shape[:2]
        self.writer = Writer(cartella, cal.offset, self.cam.fps(), (larghezza, altezza), background=True, info={
            "data": time.strftime("%Y-%m-%d %H:%M:%S"),
            "caschetto": self.eeg.name,
            "eeg_hz_dichiarati": self.eeg.nominal_hz,
            "eeg_hz_stimati": self.eeg.rate_hz(),
            "modulo_contatore": self.arg.modulo,
            "camera": self.cam.name(),
            "camera_deriva_ppm": self.mapper.drift_ppm(),
            "contatto_rumore_uv": self.contatto_rumore,
            "contatto_ampiezza_uv": self.contatto_ampiezza,
            "offset_ms": cal.offset * 1e3,
            "disaccordo_fronti_ms": cal.spread * 1e3,
            "fronti_ms": [d * 1e3 for d in cal.diffs],
            "metodo_calibrazione": "pendenza",
            "canale_occhi": cal.canale,
            "pendenze_uv_s": cal.pendenze,
            "riaperture_ms": [None if d is None else d * 1e3 for d in cal.riaperture],
            "ritardi_per_canale_ms": {k: [None if d is None else d * 1e3 for d in v]
                                      for k, v in cal.per_canale.items()},
            "gesto_video": [[c.t_close, c.t_open] for c in cal.video],
            "gesto_video_pendenza": cal.fronti_video,
            "gesto_eeg": [[c.t_close, c.t_open] for c in cal.eeg],
        })
        print(f"registrazione in {cartella}")
        self.primo_registrato = f.id
        if not self.arg.senza_gesto:

            da_video = self.gesto[0].t_close - PRIMA_DEL_GESTO_S
            for fid, tv, jpg, ear in self.prima:
                if tv >= da_video and fid < f.id:
                    self.immagini[fid] = jpg
                    self.ears[fid] = ear
                    self.allineatore.add_frame(fid, tv, adesso)
        self.prima.clear()
        self.ear_prima.clear()

    def _registra(self, f, t, ear, adesso) -> None:
        self.immagini[f.id] = f.img.copy()
        self.ears[f.id] = ear
        self.allineatore.add_frame(f.id, t, adesso)
        self._passa_eeg_e_consegna(adesso)

    def _passa_eeg_e_consegna(self, adesso) -> None:
        for s in self.eeg.since(self.ultimo_n):
            self.allineatore.add_eeg(self.eeg.label(s.n), s.n, s.values)
            self.ultimo_n = s.n
        for o in self.allineatore.pop_ready(adesso):
            self._consegna(o)

    def _consegna(self, o) -> None:
        img = self.immagini.pop(o.frame.id, None)
        fase = "calibrazione" if o.frame.id < self.primo_registrato else "registrazione"
        self.writer.write(o, img, fase, self.ears.pop(o.frame.id, None))
        if fase == "registrazione":
            self.attese.append(o.emit_time - o.frame.t_a)


    def _disegna(self, img, adesso, senza_volto) -> None:
        if self.fase == Phase.WARM_UP:
            scrivi(img, "ASSESTAMENTO...", 0, GIALLO)
            scrivi(img, f"EEG: {'ok' if self.eeg.stable() else 'in attesa'}", 1)
            scrivi(img, f"occhi: {'ok' if self.contatore.baseline() is not None else 'guarda la camera'}", 2)
            if self.eeg.stable() and self.contatore.baseline() is not None and not self.contatto_ok:
                scrivi(img, f"CONTATTO: ammicca {CONTATTO_AMMICCAMENTI} volte  ({self.contatto_info})", 3, GIALLO, 0.6)
        elif self.fase == Phase.CALIBRATION and self.t_verifica is not None:
            scrivi(img, "VERIFICA NELL'EEG...", 0, GIALLO)
        elif self.fase == Phase.CALIBRATION:
            scrivi(img, "PRONTO: chiudi gli occhi 4 volte", 0, VERDE)
            scrivi(img, f"chiusure: {self.contatore.count()}/{self.contatore.n_required}", 1)
            scrivi(img, f"tienili chiusi fino al bip (~{TENUTA_BIP_S:g} s), poi riapri", 2, BIANCO, 0.6)
        else:
            scrivi(img, f"REGISTRAZIONE  {adesso - self.t_avvio:.0f} s", 0, ROSSO)
            scrivi(img, f"EEG = video + {self.cal.offset * 1e3:.0f} ms", 1)
            scrivi(img, f"frame scritti {self.writer.frames}, incompleti {self.writer.incomplete}", 2)
        if senza_volto:
            scrivi(img, "volto non trovato", 4, ROSSO)

    def _chiudi(self) -> None:
        if self.allineatore is not None:

            fine = local_clock() + self.allineatore.max_wait_s
            while local_clock() < fine:
                self._passa_eeg_e_consegna(local_clock())
                time.sleep(0.02)
        self.cam.close()
        self.occhi.close()
        cv2.destroyAllWindows()
        self._log_f.close()
        print(f"log grezzo salvato: {self._log_f.name} ({self._log_n + 1} campioni)")
        if self.writer is not None:
            for o in self.allineatore.flush(local_clock()):
                self._consegna(o)
            self.writer.close({"pacchetti_eeg_persi": self.eeg.lost(), "eeg_hz_stimati_fine": self.eeg.rate_hz(),
                               "camera_deriva_ppm_fine": self.mapper.drift_ppm()})
            w = self.writer
            print(f"\nregistrazione: {w.frames} frame ({w.incomplete} incompleti, "
                  f"{w.per_fase.get('calibrazione', 0)} del gesto), {w.samples} campioni EEG in {w.folder}")
            if self.attese:
                a = sorted(self.attese)
                print(f"attesa per la consegna: mediana {a[len(a) // 2] * 1e3:.0f} ms, max {a[-1] * 1e3:.0f} ms")
        elif self.t_pronto is None:
            print("\nnon e' mai diventato PRONTO")
        else:
            print("\nnessuna calibrazione riuscita: niente registrazione")
        self.eeg.stop()


def main() -> int:
    arg = argomenti()
    try:
        sessione = Sessione(arg)
    except (RuntimeError, FileNotFoundError) as e:
        print(f"ERRORE: {e}")
        return 1
    sessione.esegui()
    return 0


if __name__ == "__main__":
    sys.exit(main())
