"""ev_sync - sincronizzazione EEG (Emotiv EPOC X) e video (Orbbec Gemini 335).

  clock            l'orologio comune a tutto il programma
  types            le strutture dati scambiate tra i moduli
  lower_envelope   la "retta dal basso" usata dai due orologi
  packet_timer     EEG: dal contatore del caschetto al numero e all'istante di ogni campione
  eeg_source       EEG: ricezione dal caschetto via LSL, in sottofondo
  camera_source    video: interfaccia comune delle camere
  orbbec_source    video: la camera Orbbec Gemini 335
  clock_mapper     video: dal tempo della camera all'orologio comune
  eye_state        video: occhi aperti o chiusi (EAR, con MediaPipe)
  closure_counter  video: chiusure degli occhi e gesto di avvio (4 chiusure)
  eog_closures     EEG: chiusure degli occhi viste dai canali frontali
  calibration      offset video -> EEG, misurato con il gesto
  aligner_veloce   finestra centrata sul frame (base di aligner_eeg)
  aligner_eeg      abbina ogni campione EEG al suo frame, appena arriva
  writer           i file di una registrazione
  report           verifica di una registrazione gia' fatta
  volto            parametri del volto: posa della testa, occhi, sguardo
  ammiccamenti     ammiccamenti dal video, confrontati con l'EEG
  sounds           i bip
  vista_live       pannello EAR + EEG sotto il video
"""
