"""ev_sync - sincronizzazione EEG (Emotiv EPOC X) e video (Orbbec Gemini 335).

  clock            l'orologio comune a tutto il programma
  types            costanti e tipi comuni (canali dell'EPOC X, fasi della registrazione)
  lower_envelope   la "retta dal basso" usata dai due orologi
  packet_timer     EEG: dal contatore del caschetto al numero e all'istante di ogni campione
  eeg_source       EEG: ricezione dal caschetto via LSL, in sottofondo
  orbbec_source    video: la camera Orbbec Gemini 335
  clock_mapper     video: dal tempo della camera all'orologio comune
  eye_state        video: occhi aperti o chiusi (EAR, con MediaPipe)
  closure_counter  video: chiusure degli occhi e gesto di avvio (4 chiusure)
  eog_closures     EEG: movimenti degli occhi visti dai canali frontali
  calibration      offset video -> EEG, misurato con il gesto
  aligner_eeg      abbina ogni campione EEG al suo frame
  writer           i file di una registrazione
  cartelle         dove stanno le registrazioni, quali analizzare
  report           verifica di una registrazione gia' fatta
  volto            parametri del volto: posa della testa, occhi, sguardo
  ammiccamenti     ammiccamenti dal video, confrontati con l'EEG
  sounds           i bip
  vista_live       pannello EAR + EEG sotto il video
"""
