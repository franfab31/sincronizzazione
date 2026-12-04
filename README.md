# Sincronizzazione EEG + video

Registra la camera **Orbbec Gemini 335** e l'EEG del caschetto **Emotiv EPOC X** allineati: ogni campione EEG
viene abbinato al frame video del suo istante, dal vivo, e tutto va su file. L'allineamento si calibra all'inizio
di ogni registrazione con un gesto: **chiudere e riaprire gli occhi 4 volte**.

Precisione misurata (7 sessioni, una persona): errore residuo entro ±12 ms, jitter ~10 ms, nessuna deriva
in 30 minuti, nessun dato perso con il PC libero da altri programmi.

## Installazione

Serve **Python 3.8–3.13** (l'SDK Orbbec non si installa su 3.14).

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python .venv\Lib\site-packages\pyorbbecsdk\shared\setup_env.py

L'ultimo comando registra su Windows i metadati della camera (una volta, con la Orbbec collegata): senza,
la camera non dà il tempo hardware dei frame. Il modello di MediaPipe è in `models/face_landmarker.task`.

## Prima di registrare

1. **Caschetto:** feltrini ben umidi, AF3 e AF4 verdi in EmotivPRO.
2. **Uscita LSL** in EmotivPRO: Settings → Lab Streaming Layer → Data stream = EEG → Start.
3. **Controlli** (facoltativi):

       python apps/prova_camera.py                  # la camera: deve dire "tempo hardware"
       python apps/controlla_caschetto.py --secondi 30   # lo stream EEG: COUNTER + 14 canali

## Registrare

    python apps/registra.py                  # fino a ESC
    python apps/registra.py --durata 600     # 10 minuti

1. **ASSESTAMENTO:** guarda la camera a occhi aperti per qualche secondo.
2. **PRONTO** (bip grave): chiudi gli occhi **di scatto**, tienili chiusi fino al bip acuto (~2 s), riapri;
   **4 volte**. Il programma cerca il gesto nell'EEG e calcola l'offset EEG − video.
3. **REGISTRAZIONE:** fino a ESC o fino a `--durata`. Tieni il PC libero da programmi pesanti.

Opzioni utili:

| Opzione | Cosa fa |
|---|---|
| `--durata S` | si ferma da sola dopo S secondi |
| `--controlli M` | ogni M minuti 3 bip: a ogni bip chiudi gli occhi di scatto (~1 s). Servono al rapporto per verificare l'allineamento nel tempo |
| `--mostra-eeg` | mostra EAR ed EEG degli occhi sotto il video |
| `--cartella C` | dove salvare (default `registrazioni/`) |

**Se il segnale si interrompe** (più di 0,5 s senza EEG, campioni EEG mancanti o frame mancanti, oppure
la camera si ferma), l'offset potrebbe non essere più valido: la registrazione si chiude e resta salvata,
con `"interrotta": true` e il motivo in `info.json`, e il programma riparte dalle 4 chiusure in una
cartella nuova (`"parte": 2`, `"continua_da"`). I buchi brevi non si riempiono: i campioni mancanti
semplicemente non ci sono in `eeg.csv` (il numero `n` salta). La soglia è `SOGLIA_PERDITA_S` in
`apps/registra.py`.
Intanto la finestra resta aperta con il messaggio in rosso (il video, o lo schermo nero se la camera
è scollegata) e caschetto e camera si ricollegano da soli: quando tornano, si rifà il gesto. ESC per
uscire in qualsiasi momento.

## I file di una registrazione (`registrazioni/<data_ora>/`)

| File | Contenuto |
|---|---|
| `video.mp4` | le immagini; il frame k del video è la riga k di `frames.csv` |
| `frames.csv` | un frame per riga: `frame, t_video, t_eeg, n_campioni, completo, fase, ear, n_primo, n_ultimo` |
| `eeg.csv` | un campione per riga: `n, t`, i 14 canali grezzi a 256 Hz, `frontal`, `frame` (il frame a cui appartiene) |
| `info.json` | la calibrazione (`offset_ms`: EEG = video + offset, `canale_occhi`) e il riepilogo |
| `controlli.csv` | gli istanti dei bip di controllo, se usati |

Tutti i tempi `t_eeg` e `t` sono sullo stesso orologio: un frame e i suoi campioni EEG hanno lo stesso valore
di `frame` in `eeg.csv`.

## Analizzare

Tutti i programmi di analisi funzionano allo stesso modo: senza argomenti l'ultima registrazione, con una
o più cartelle quelle, con `--tutte` tutte quelle in `registrazioni/`.

    python apps/analizza.py rapporto            # allineamento e completezza
    python apps/analizza.py rapporto --tutte    # tutte, con una tabella finale
    python apps/analizza.py rivedi              # video + EEG degli occhi, frame per frame
    python apps/analizza.py rivedi --t 125.3    # da un istante preciso

Il **rapporto** confronta ogni chiusura degli occhi vista nel video con la stessa chiusura nell'EEG e dà
offset residuo, jitter, deriva e perdite di dati. In `rivedi`: spazio play/pausa, `d`/`a` un frame,
`l`/`j` ±1 s, `+`/`-` zoom, ESC esci.

Parametri dal video (dopo la registrazione):

    python apps/parametri_video.py              # posa della testa, distanza, occhi, sguardo per ogni frame
    python apps/parametri_video.py --mostra     # guardando i valori sul video
    python apps/ammiccamenti.py                 # ammiccamenti dal video, confrontati con l'EEG

`parametri_video.py` scrive `parametri_video.csv` (stesso `t_eeg` di `frames.csv`, quindi già allineato
all'EEG). Segni: yaw positivo = testa girata a sinistra, pitch positivo = testa in giù, roll positivo =
inclinata verso la spalla destra; sguardo orizzontale positivo = verso sinistra, verticale positivo = in su.

## La libreria `ev_sync`

| Modulo | Compito |
|---|---|
| `eeg_source`, `packet_timer` | ricezione dell'EEG via LSL e istante di ogni campione |
| `orbbec_source`, `clock_mapper` | camera e istante di ogni frame sull'orologio comune |
| `eye_state`, `closure_counter` | occhi aperti/chiusi (EAR) e gesto delle 4 chiusure |
| `eog_closures`, `calibration` | chiusure nell'EEG frontale e calcolo dell'offset |
| `aligner_eeg` | abbina ogni campione EEG al suo frame |
| `writer` | scrittura dei file |
| `cartelle`, `report` | quali registrazioni analizzare; verifica di una registrazione |
| `volto`, `ammiccamenti` | parametri dal video |
| `sounds`, `vista_live` | bip e pannello EAR + EEG |
