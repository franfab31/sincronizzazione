"""Dove stanno le registrazioni, e quali analizzare.

Tutti i programmi di analisi funzionano allo stesso modo: senza argomenti l'ultima registrazione,
con una o piu' cartelle quelle, con --tutte tutte quelle in registrazioni/.
"""
from __future__ import annotations

import os

RADICE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRAZIONI = os.path.join(RADICE, "registrazioni")


def registrazioni() -> list[str]:
    """Le cartelle in registrazioni/ con frames.csv, dalla piu' vecchia alla piu' recente."""
    if not os.path.isdir(REGISTRAZIONI):
        return []
    return [os.path.join(REGISTRAZIONI, n) for n in sorted(os.listdir(REGISTRAZIONI))
            if os.path.exists(os.path.join(REGISTRAZIONI, n, "frames.csv"))]


def da_analizzare(cartelle: list[str] | None, tutte: bool) -> list[str]:
    """Le cartelle scelte sulla riga di comando, oppure tutte, oppure l'ultima."""
    if tutte:
        return registrazioni()
    if cartelle:
        return list(cartelle)
    return registrazioni()[-1:]
