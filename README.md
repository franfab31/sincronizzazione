# EEG + video sync — versione 3

Python 3.8–3.13.

## Installazione

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python .venv\Lib\site-packages\pyorbbecsdk\shared\setup_env.py
```

## Prova camera

```
python apps/prova_camera.py
```

## Controllo caschetto

```
python apps/controlla_caschetto.py --secondi 30
```

## Registrazione

```
python apps/registra.py
```

## Analisi

```
python apps/analizza.py rivedi
python apps/analizza.py rapporto
python apps/analizza.py rapporto --tutte
python apps/analizza.py esplora
python apps/analizza.py rivedi registrazioni/<data_ora>
```
