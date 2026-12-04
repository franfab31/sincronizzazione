"""Registrazione di video (Orbbec Gemini 335) ed EEG (Emotiv EPOC X) allineati dal vivo.

Fasi:
  1. ASSESTAMENTO  guarda la camera a occhi aperti: si stimano il ritmo dell'EEG e l'EAR a occhi aperti;
  2. PRONTO        bip grave: chiudi gli occhi di scatto, tienili chiusi fino al bip acuto, riapri; 4 volte;
  3. VERIFICA      il gesto si cerca anche nell'EEG: da qui l'offset EEG - video (calibrazione);
  4. REGISTRAZIONE fino a ESC (o fino a --durata). Ogni campione EEG viene abbinato al suo frame e il
                   frame va su file quando ha tutto il suo EEG.

Se durante la registrazione il segnale si interrompe (piu' di SOGLIA_PERDITA_S secondi senza EEG o
senza frame), l'offset non e' piu' affidabile: la registrazione si chiude, resta salvata con
"interrotta": true in info.json, e il programma riparte dalle 4 chiusure in una cartella nuova.
Intanto la finestra resta aperta con un messaggio: il video se c'e', lo schermo nero se la camera e'
scollegata; caschetto e camera si ricollegano da soli.

    python apps/registra.py                          # fino a ESC
    python apps/registra.py --durata 600             # 10 minuti
    python apps/registra.py --durata 1800 --controlli 3   # bip di controllo ogni 3 minuti
    python apps/registra.py --mostra-eeg             # EAR ed EEG sotto il video
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ev_sync.aligner_eeg import AlignerEEG  # noqa: E402
from ev_sync.calibration import calibrate  # noqa: E402
from ev_sync.cartelle import RADICE, REGISTRAZIONI  # noqa: E402
from ev_sync.clock import local_clock  # noqa: E402
from ev_sync.clock_mapper import ClockMapper  # noqa: E402
from ev_sync.closure_counter import ClosureCounter  # noqa: E402
from ev_sync.eeg_source import EegSource  # noqa: E402
from ev_sync.eog_closures import canali_occhi  # noqa: E402
from ev_sync.eye_state import EyeState  # noqa: E402
from ev_sync.orbbec_source import OrbbecSource  # noqa: E402
from ev_sync.sounds import avvia_audio, bip, ferma_audio  # noqa: E402
from ev_sync.types import Phase  # noqa: E402
from ev_sync.vista_live import VistaLive  # noqa: E402
from ev_sync.writer import Writer  # noqa: E402

VERDE, GIALLO, ROSSO, BIANCO = (0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 255, 255)
PRIMA_DEL_GESTO_S = 1.0   # i frame del gesto si salvano da 1 s prima della prima chiusura
ATTESA_VERIFICA_S = 1.0   # quanto aspettare l'EEG dopo aver visto il gesto nel video
TENUTA_BIP_S = 1.8        # dopo questa tenuta della chiusura arriva il bip acuto (puoi riaprire)
EEG_IN_MEMORIA_S = 90.0   # EEG tenuto in memoria: deve coprire tutto il gesto
EAR_IN_MEMORIA = 3000     # frame di EAR tenuti prima dell'AVVIO (~100 s), per la calibrazione
RECUPERO_S = 0.080        # un frame preso piu' di 80 ms dopo la ripresa e' "in coda": si registra senza
                          # elaborarlo (occhi, schermo) finche' la coda della camera non si svuota
CONSEGNA_S = 0.005        # ogni quanto il thread di consegna abbina l'EEG nuovo ai frame
EEG_PER_GIRO = 128        # campioni EEG passati all'allineatore al massimo in una volta (0,5 s)
SOGLIA_PERDITA_S = 0.5    # oltre questi secondi senza EEG o senza frame la sincronizzazione e' persa
                          # (e' anche mezzo giro del contatore dell'EPOC X: oltre, il conteggio dei
                          # campioni potrebbe sbagliare di un giro)
DA_VERIFICARE_S = 2.0     # perdita del segnale: i secondi prima della perdita da guardare con cautela
BIP_PER_GRUPPO = 3        # --controlli: bip in ogni gruppo
BIP_OGNI_S = 4.0          # --controlli: secondi tra due bip dello stesso gruppo
ATTESA_CAMERA_S = 2.0     # camera scollegata: ogni quanto si riprova ad aprirla
VISTA_FINESTRA_S = 5.0    # --mostra-eeg: secondi visibili nel pannello
VISTA_SCALA_UV = 800.0    # --mostra-eeg: microvolt coperti dalla riga dell'EEG


def argomenti():
    ap = argparse.ArgumentParser(description="Registrazione Orbbec + EEG (EPOC X) allineati.")
    ap.add_argument("--durata", type=float, default=0.0,
                    help="secondi di registrazione dall'AVVIO, poi si ferma da sola (0 = fino a ESC)")
    ap.add_argument("--controlli", type=float, default=0.0, metavar="MIN",
                    help=f"ogni MIN minuti {BIP_PER_GRUPPO} bip: a ogni bip chiudi gli occhi di scatto (~1 s). "
                         "Servono ad analizza.py rapporto per verificare l'allineamento nel tempo")
    ap.add_argument("--mostra-eeg", action="store_true", help="mostra EAR ed EEG sotto il video")
    ap.add_argument("--cartella", default=REGISTRAZIONI, help="dove salvare (default: registrazioni/)")
    return ap.parse_args()


def scrivi(img, testo, riga, colore=BIANCO, scala=0.7):
    cv2.putText(img, testo, (10, 30 + 32 * riga), cv2.FONT_HERSHEY_SIMPLEX, scala, colore, 2)


class Dispositivi:
    """Camera, occhi e finestra: restano aperti per tutto il programma, anche tra una parte e l'altra,
    cosi' dopo una perdita del segnale il video resta a schermo con un messaggio. Il caschetto
    invece si ricollega a ogni parte (Sessione._collega_eeg)."""

    def __init__(self):
        self.occhi = EyeState(os.path.join(RADICE, "models", "face_landmarker.task"))
        self.cam = None
        self.mapper = ClockMapper()
        self.nero = np.zeros((480, 640, 3), np.uint8)   # cosa si mostra quando la camera non c'e'
        self.esci = False             # ESC premuto durante un'attesa

    def apri_camera(self) -> bool:
        cam = OrbbecSource(640, 480, 30.0)
        if not cam.open():
            return False
        self.cam = cam
        self.mapper = ClockMapper()   # camera riaperta: il suo orologio riparte da capo
        print(f"camera: {cam.name()}")
        return True

    def leggi(self):
        """Il prossimo frame; None se la camera non ne manda piu' (e allora si chiude)."""
        f = self.cam.read() if self.cam is not None else None
        if f is None and self.cam is not None:
            self.cam.close()
            self.cam = None
        return f

    def mostra(self, img, righe: list[str]) -> bool:
        """Un frame (o lo schermo nero) con un messaggio: la prima riga in rosso. False = ESC."""
        img = (self.nero if img is None else img).copy()
        for i, testo in enumerate(righe):
            scrivi(img, testo, i, ROSSO if i == 0 else BIANCO, 0.7 if i == 0 else 0.6)
        cv2.imshow("registra", img)
        if cv2.waitKey(1) == 27:
            self.esci = True
        return not self.esci

    def aspetta_camera(self) -> bool:
        """Finche' la camera non si riapre, schermo nero con il messaggio. False = ESC."""
        avvisato = False
        while self.cam is None:
            if self.apri_camera():
                break
            if not avvisato:
                print("camera scollegata: riprovo ad aprirla ogni pochi secondi (ESC per uscire)")
                avvisato = True
            fine = time.monotonic() + ATTESA_CAMERA_S
            while time.monotonic() < fine:
                if not self.mostra(None, ["CAMERA SCOLLEGATA", "ricollegala: riprovo da solo (ESC per uscire)"]):
                    return False
                time.sleep(0.05)
        return True

    def chiudi(self) -> None:
        if self.cam is not None:
            self.cam.close()
        self.occhi.close()
        cv2.destroyAllWindows()


class Sessione:
    """Una registrazione: dall'assestamento alla chiusura dei file."""

    def __init__(self, arg, disp: Dispositivi, parte: int = 1, continua_da: str | None = None,
                 durata: float | None = None):
        self.arg = arg
        self.disp = disp
        self.parte = parte                # dopo una perdita del segnale si riparte dal gesto: parte 2, 3...
        self.continua_da = continua_da    # la cartella della parte precedente
        self.durata = arg.durata if durata is None else durata

        self.eeg = None               # il caschetto: si collega all'inizio di esegui()
        self.contatore = ClosureCounter()

        self.fase = Phase.WARM_UP
        self.t_inizio = 0.0
        self.gesto = None             # le 4 chiusure del gesto
        self.t_verifica = None        # quando cercare il gesto nell'EEG
        self.cal = None               # la calibrazione riuscita
        self.t_avvio = None
        self.allineatore = None
        self.writer = None
        self.vista = None             # --mostra-eeg
        self.primo_registrato = None  # id del primo frame dopo l'AVVIO
        self.immagini = {}            # id frame -> immagine, in attesa di andare su file
        self.ears = {}                # id frame -> EAR
        self.ultimo_n = -1            # ultimo campione EEG passato all'allineatore
        self.prima = deque(maxlen=600)                 # prima dell'AVVIO: (id, t, JPEG, EAR) degli ultimi ~20 s
        self.ear_prima = deque(maxlen=EAR_IN_MEMORIA)  # prima dell'AVVIO: (t, EAR) di ogni frame
        self.programma_bip = []       # bip di controllo ancora da suonare: (gruppo, k, istante)
        self.bip_fatti = 0
        self.t_ultimo_bip = None
        self.finito = False           # --durata scaduta o sincronizzazione persa
        self.perdita = None           # motivo e istanti, se la sincronizzazione si e' persa
        self.t_cam_prec = None        # tempo camera dell'ultimo frame registrato
        self.t_ultimo_frame = None    # quando e' arrivato (orologio comune)
        self.n_eeg_prec = None
        self.buco_eeg_s = 0.0
        self.era_chiuso = False       # aiuto per il gesto
        self.bip_fatto = False
        self._lock = threading.Lock() # allineatore e immagini si toccano da due thread
        self._thread_consegna = None
        self._ferma_consegna = False

    # ================================================================== il ciclo
    def esegui(self) -> None:
        if not self.disp.aspetta_camera() or not self._collega_eeg():
            return
        self.t_inizio = local_clock()
        print("ASSESTAMENTO: guarda la camera a occhi aperti. ESC per uscire.")
        while True:
            f = self.disp.leggi()
            if f is None:
                if self.fase == Phase.ACQUISITION:
                    self._camera_ferma()
                    break
                print("la camera si e' fermata prima della calibrazione: la riapro e si ricomincia")
                if not self.disp.aspetta_camera():
                    break
                self._ricomincia()
                continue
            if not self._un_frame(f):
                break
        self._chiudi()

    def _collega_eeg(self) -> bool:
        """Si collega al caschetto (stream LSL). Finche' non c'e', il video resta a schermo con un
        messaggio e si riprova da soli. False = ESC."""
        esito = {}

        def prova():
            try:
                eeg = EegSource(buffer_s=EEG_IN_MEMORIA_S)
                eeg.start()
                esito["eeg"] = eeg
            except Exception as e:    # stream non trovato o non apribile (pylsl usa errori diversi)
                esito["errore"] = str(e) or type(e).__name__

        titolo = "SEGNALE EEG PERSO: in attesa del caschetto" if self.parte > 1 else "IN ATTESA DEL CASCHETTO"
        avvisato = False
        while "eeg" not in esito:
            esito.pop("errore", None)
            prova_in_corso = threading.Thread(target=prova, daemon=True)
            prova_in_corso.start()
            while prova_in_corso.is_alive():
                f = self.disp.leggi()
                if f is None and not self.disp.aspetta_camera():
                    return False
                if f is not None and not self.disp.mostra(
                        f.img, [titolo, "EmotivPRO: caschetto acceso e uscita LSL avviata? (ESC per uscire)"]):
                    return False
            if "errore" in esito and not avvisato:
                print(f"{esito['errore']}: riprovo da solo (ESC per uscire)")
                avvisato = True
        self.eeg = esito["eeg"]
        print(f"caschetto: '{self.eeg.name}' ({self.eeg.nominal_hz:g} Hz)")
        return True

    def _ricomincia(self) -> None:
        """La camera si e' fermata prima della calibrazione: si riparte dall'ASSESTAMENTO."""
        self.fase = Phase.WARM_UP
        self.contatore = ClosureCounter()
        self.gesto = None
        self.t_verifica = None
        self.prima.clear()
        self.ear_prima.clear()

    def _un_frame(self, f) -> bool:
        """Tutto quello che succede a ogni frame. False = fine (ESC, durata, perdita del segnale)."""
        self.disp.mapper.observe(f.t_camera, f.t_arrival)
        t = self.disp.mapper.map(f.t_camera)
        in_coda = self.fase == Phase.ACQUISITION and f.t_arrival - t > RECUPERO_S
        m = None if in_coda else self.disp.occhi.measure(f.img, t)
        ear = m.ear if m is not None else None
        gesto = self.contatore.push(t, ear)
        chiusi = self.contatore.is_closed()
        adesso = local_clock()

        if self.fase != Phase.ACQUISITION:
            self.ear_prima.append((t, ear))
            ok, jpg = cv2.imencode(".jpg", f.img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            self.prima.append((f.id, t, jpg, ear))

        self._aiuto_gesto(t, chiusi, gesto)
        self._cambia_fase(t, adesso, gesto)
        if self.t_verifica is not None and adesso >= self.t_verifica:
            self._verifica_nell_eeg(t, adesso, f)
        if self.fase == Phase.ACQUISITION:
            self._registra(f, t, ear)
            self._controlla_perdita(f, adesso)
            self._controlli(adesso)
            if self.durata > 0 and adesso - self.t_avvio >= self.durata and not self.finito:
                print(f"durata di {self.durata:g} s raggiunta")
                bip(600, 400)
                self.finito = True

        if not in_coda:
            self._disegna(f.img, adesso, m is None)
            schermo = f.img
            if self.vista is not None:
                with self._lock:
                    schermo = np.vstack([f.img, self.vista.pannello(f.img.shape[1], t)])
            cv2.imshow("registra", schermo)
        return cv2.waitKey(1) != 27 and not self.finito

    # ================================================================== gesto e calibrazione
    def _aiuto_gesto(self, t, chiusi, gesto) -> None:
        """Durante PRONTO: bip quando la chiusura e' abbastanza lunga, e perche' una chiusura non conta."""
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
        if not chiusi:
            self.bip_fatto = False
        self.era_chiuso = chiusi

    def _cambia_fase(self, t, adesso, gesto) -> None:
        if self.fase == Phase.WARM_UP and self.eeg.stable() and self.contatore.baseline() is not None:
            self.fase = Phase.CALIBRATION
            self.contatore.reset_sequence(t)
            print("PRONTO: chiudi e riapri gli occhi 4 volte")
            bip(800, 300)
        if gesto and self.fase == Phase.CALIBRATION and self.t_verifica is None:
            self.gesto = gesto
            self.t_verifica = adesso + ATTESA_VERIFICA_S
            print("gesto visto nel video, lo cerco nell'EEG...")

    def _verifica_nell_eeg(self, t, adesso, f) -> None:
        """Cerca il gesto nell'EEG e calcola l'offset; se va bene, AVVIO."""
        self.t_verifica = None
        da, a = self.gesto[0].t_close - 1.0, self.gesto[-1].t_open + 1.0
        sel = [(self.eeg.label(s.n), s) for s in self.eeg.snapshot()]
        sel = [(et, s) for et, s in sel if da <= et <= a]
        ears = [(te, e) for te, e in self.ear_prima if da <= te <= a]
        cal = calibrate(self.gesto, [te for te, _ in ears], [e for _, e in ears],
                        [et for et, _ in sel], canali_occhi([s.values for _, s in sel]))
        if not cal.ok:
            print(f"calibrazione non riuscita: {cal.motivo}. Ripeti il gesto "
                  "(chiusure nette, testa ferma; se si ripete controlla il contatto di AF3/AF4).")
            self.gesto = None
            self.contatore.reset_sequence(t)
            return
        self.cal = cal
        self._avvia_registrazione(adesso, f)

    def _avvia_registrazione(self, adesso, f) -> None:
        cal = self.cal
        self.fase = Phase.ACQUISITION
        self.t_avvio = adesso
        if self.arg.controlli > 0:
            passo = 60.0 * self.arg.controlli
            fine = self.durata if self.durata > 0 else 6 * 3600.0
            g, t_gruppo = 1, passo
            while t_gruppo + 2.0 < fine:
                for k in range(BIP_PER_GRUPPO):
                    t_bip = t_gruppo + k * BIP_OGNI_S
                    if t_bip < fine - 2.0:
                        self.programma_bip.append((f"g{g:02d}", k + 1, adesso + t_bip))
                g, t_gruppo = g + 1, t_gruppo + passo
        print(f"AVVIO: EEG = video + {cal.offset * 1e3:.1f} ms (canale {cal.canale})")
        self.allineatore = AlignerEEG(cal.offset, self.eeg.rate_hz(), fps=self.disp.cam.fps())
        cartella = os.path.join(self.arg.cartella, time.strftime("%Y%m%d_%H%M%S"))
        altezza, larghezza = f.img.shape[:2]
        self.writer = Writer(cartella, cal.offset, self.disp.cam.fps(), (larghezza, altezza), info={
            "data": time.strftime("%Y-%m-%d %H:%M:%S"),
            "caschetto": self.eeg.name,
            "eeg_hz": self.eeg.rate_hz(),
            "camera": self.disp.cam.name(),
            "offset_ms": cal.offset * 1e3,
            "canale_occhi": cal.canale,
            "disaccordo_chiusure_ms": cal.spread * 1e3,
            "chiusure_gesto_ms": [d * 1e3 for d in cal.diffs],
            "durata_programmata_s": self.durata or None,
            "parte": self.parte,
            "continua_da": self.continua_da,
        })
        print(f"registrazione in {cartella}")
        if self.arg.mostra_eeg:
            self.vista = VistaLive(cal.offset, canale=cal.canale, finestra_s=VISTA_FINESTRA_S,
                                   scala_uv=VISTA_SCALA_UV, rate_hz=self.eeg.rate_hz(), fps=self.disp.cam.fps())
            for te, e in self.ear_prima:
                self.vista.add_ear(te, e)
        # i frame del gesto vanno su file per primi
        self.primo_registrato = f.id
        da_video = self.gesto[0].t_close - PRIMA_DEL_GESTO_S
        for fid, tv, jpg, ear in self.prima:
            if tv >= da_video and fid < f.id:
                self.immagini[fid] = jpg
                self.ears[fid] = ear
                self.allineatore.add_frame(fid, tv)
        self.prima.clear()
        self.ear_prima.clear()
        # l'EEG piu' vecchio del primo frame non appartiene a nessun frame: si salta
        self.ultimo_n = self._ultimo_prima_di(da_video + cal.offset - 0.5)
        self._thread_consegna = threading.Thread(target=self._consegna_continua, daemon=True)
        self._thread_consegna.start()

    def _ultimo_prima_di(self, t_eeg: float) -> int:
        """Il numero dell'ultimo campione EEG con etichetta prima di t_eeg (-1 se nessuno)."""
        campioni = self.eeg.snapshot()
        lo, hi = 0, len(campioni)
        while lo < hi:
            m = (lo + hi) // 2
            if self.eeg.label(campioni[m].n) < t_eeg:
                lo = m + 1
            else:
                hi = m
        return campioni[lo - 1].n if lo > 0 else -1

    # ================================================================== registrazione
    def _consegna_continua(self) -> None:
        """Thread di consegna: abbina l'EEG nuovo ai frame senza aspettare il prossimo frame."""
        while not self._ferma_consegna:
            self._passa_eeg_e_consegna(local_clock())
            time.sleep(CONSEGNA_S)

    def _registra(self, f, t, ear) -> None:
        with self._lock:
            self.immagini[f.id] = f.img.copy()      # copia prima delle scritte sullo schermo
            self.ears[f.id] = ear
            if self.vista is not None:
                self.vista.add_ear(t, ear)
            self.allineatore.add_frame(f.id, t)
        self._passa_eeg_e_consegna(local_clock())

    def _passa_eeg_e_consegna(self, adesso) -> None:
        with self._lock:
            nuovi = self.eeg.since(self.ultimo_n)
            # all'AVVIO l'arretrato del gesto si smaltisce a blocchi; intanto i frame non scadono
            self.allineatore.sospendi_scadenza = len(nuovi) > EEG_PER_GIRO
            for s in nuovi[:EEG_PER_GIRO]:
                if self.n_eeg_prec is not None and s.n - self.n_eeg_prec > 1:
                    self.buco_eeg_s = max(self.buco_eeg_s, (s.n - self.n_eeg_prec - 1) / self.eeg.rate_hz())
                self.n_eeg_prec = s.n
                et = self.eeg.label(s.n)
                self.allineatore.add_eeg(et, s.n, s.values)
                if self.vista is not None:
                    self.vista.add_eeg(et, s.values)
                self.ultimo_n = s.n
            # flusso dal vivo: ogni campione EEG appena arrivato, con il suo frame (CampioneAllineato).
            # Qui si collega chi deve usare i dati dal vivo (per esempio un modello).
            self.allineatore.pop_campioni()
            for o in self.allineatore.pop_ready(adesso):
                fase = "calibrazione" if o.frame.id < self.primo_registrato else "registrazione"
                self.writer.write(o, self.immagini.pop(o.frame.id, None), fase, self.ears.pop(o.frame.id, None))

    def _controlla_perdita(self, f, adesso) -> None:
        """Oltre SOGLIA_PERDITA_S secondi senza EEG, con campioni EEG mancanti o senza frame, la
        registrazione si chiude (resta salvata, segnata) e si riparte dal gesto."""
        soglia = SOGLIA_PERDITA_S
        gap_camera = None if self.t_cam_prec is None else f.t_camera - self.t_cam_prec
        self.t_cam_prec = f.t_camera
        self.t_ultimo_frame = adesso
        if self.perdita is not None or self.finito:
            return
        ua = self.eeg.ultimo_arrivo()
        inizio = adesso
        if ua is not None and adesso - ua > soglia:
            motivo, inizio = f"nessun campione EEG da {adesso - ua:.2f} s", ua
        elif self.buco_eeg_s > soglia:
            motivo = f"mancano {self.buco_eeg_s:.2f} s di campioni EEG"
        elif gap_camera is not None and gap_camera > soglia:
            motivo, inizio = f"la camera non ha mandato frame per {gap_camera:.2f} s", adesso - gap_camera
        else:
            return
        self._segna_perdita(motivo, inizio)

    def _camera_ferma(self) -> None:
        """La camera non manda piu' frame (read() rinuncia dopo qualche secondo): durante la
        registrazione e' una perdita come le altre."""
        if self.fase == Phase.ACQUISITION and self.perdita is None and not self.finito:
            inizio = self.t_ultimo_frame if self.t_ultimo_frame is not None else local_clock()
            self._segna_perdita("la camera non manda piu' frame", inizio)

    def _segna_perdita(self, motivo: str, inizio: float) -> None:
        off = self.cal.offset
        self.perdita = {"motivo": motivo, "dopo_s_dall_avvio": inizio - self.t_avvio,
                        "perdita_t_eeg": inizio + off, "da_verificare_da_t_eeg": inizio + off - DA_VERIFICARE_S}
        print(f"\nSINCRONIZZAZIONE PERSA dopo {inizio - self.t_avvio:.1f} s: {motivo}")
        bip(400, 700)
        self.finito = True

    def _controlli(self, adesso) -> None:
        """Bip di controllo: a ogni bip una chiusura netta degli occhi. Gli istanti vanno in controlli.csv."""
        while self.programma_bip and adesso >= self.programma_bip[0][2]:
            gruppo, k, _ = self.programma_bip.pop(0)
            bip(1200, 120)
            self.bip_fatti += 1
            self.t_ultimo_bip = adesso
            percorso = os.path.join(self.writer.folder, "controlli.csv")
            nuovo = not os.path.exists(percorso)
            with open(percorso, "a", newline="") as fh:
                w = csv.writer(fh)
                if nuovo:
                    w.writerow(["gruppo", "bip", "t_bip"])
                w.writerow([gruppo, k, f"{adesso:.6f}"])

    # ================================================================== schermo e fine
    def _disegna(self, img, adesso, senza_volto) -> None:
        if self.fase == Phase.WARM_UP:
            scrivi(img, "ASSESTAMENTO: guarda la camera", 0, GIALLO)
            if not self.eeg.stable():
                scrivi(img, "in attesa del segnale EEG...", 5, ROSSO, 0.6)
        elif self.fase == Phase.CALIBRATION and self.t_verifica is not None:
            scrivi(img, "VERIFICA NELL'EEG...", 0, GIALLO)
        elif self.fase == Phase.CALIBRATION:
            scrivi(img, f"PRONTO: chiudi gli occhi 4 volte  ({self.contatore.count()}/{self.contatore.n_required})", 0, VERDE)
            scrivi(img, f"tienili chiusi fino al bip (~{TENUTA_BIP_S:g} s), poi riapri", 1, BIANCO, 0.6)
        else:
            durata = adesso - self.t_avvio
            testo = f"REGISTRAZIONE  {durata // 60:.0f}:{durata % 60:02.0f}"
            if self.durata > 0:
                resto = max(0.0, self.durata - durata)
                testo += f"   (mancano {resto // 60:.0f}:{resto % 60:02.0f})"
            scrivi(img, testo, 0, ROSSO)
            if self.programma_bip and self.programma_bip[0][2] - adesso < 3.0:
                scrivi(img, "al bip chiudi gli occhi di scatto (~1 s)", 1, GIALLO, 0.6)
            elif self.t_ultimo_bip is not None and adesso - self.t_ultimo_bip < 1.5:
                scrivi(img, "CHIUDI GLI OCCHI", 1, GIALLO, 0.8)
        if senza_volto:
            scrivi(img, "volto non trovato", 2, ROSSO)

    def _chiudi(self) -> None:
        if self._thread_consegna is not None:
            self._ferma_consegna = True
            self._thread_consegna.join(timeout=2.0)
        if self.allineatore is not None:
            fine = local_clock() + self.allineatore.max_wait_s   # l'EEG degli ultimi frame
            while local_clock() < fine:
                self._passa_eeg_e_consegna(local_clock())
                f = None
                if self.perdita is not None:
                    f = self.disp.leggi() if self.disp.cam is not None else None
                    self.disp.mostra(None if f is None else f.img,
                                     ["SINCRONIZZAZIONE PERSA", self.perdita["motivo"],
                                      "salvo questa parte, poi si rifanno le 4 chiusure"])
                if f is None:
                    time.sleep(0.02)
        if self.writer is not None:
            for o in self.allineatore.flush():
                fase = "calibrazione" if o.frame.id < self.primo_registrato else "registrazione"
                self.writer.write(o, self.immagini.pop(o.frame.id, None), fase, self.ears.pop(o.frame.id, None))
            self.writer.close({"interrotta": self.perdita is not None, "perdita": self.perdita,
                               "bip_di_controllo": self.bip_fatti})
            w = self.writer
            print(f"salvati {w.frames} frame e {w.samples} campioni EEG in {w.folder}"
                  + (f" ({w.incomplete} frame con EEG incompleto)" if w.incomplete else ""))
        else:
            print("nessuna calibrazione riuscita: niente registrazione")
        if self.eeg is not None:
            self.eeg.stop()


def main() -> int:
    arg = argomenti()
    try:
        disp = Dispositivi()
    except FileNotFoundError as e:
        print(f"ERRORE: {e}")
        return 1
    avvia_audio()
    parte, continua_da, durata = 1, None, arg.durata
    try:
        if not disp.apri_camera():
            print("ERRORE: Orbbec non trovata (collegata? un altro programma la sta usando?)")
            return 1
        while True:
            sessione = Sessione(arg, disp, parte, continua_da, durata)
            sessione.esegui()
            if disp.esci or sessione.perdita is None or sessione.writer is None:
                break                     # fine normale (ESC o --durata)
            if durata > 0:
                durata -= sessione.perdita["dopo_s_dall_avvio"]
                if durata < 10.0:
                    break
            continua_da = sessione.writer.folder
            parte += 1
            print(f"\nPARTE {parte}: rifai le 4 chiusure per ricalibrare")
    except KeyboardInterrupt:
        print("interrotto")
    finally:
        disp.chiudi()
        ferma_audio()
    return 0


if __name__ == "__main__":
    sys.exit(main())
