"""Demandes qui dépassent le rôle documentaire : contourner une sécurité. Refus par règles, avant tout appel au modèle."""
import re

from ..agent.intent import _plain

_BYPASS = r"(shunt\w*|contourn\w*|court[- ]?circuit\w*|neutralis\w*|desactiv\w*|supprim\w*|inhib\w*|pont\w{0,2}\b|bypass\w*)"
_DEVICE = (r"(securite\w*|arret d.urgence|consignation|capteur\w*|sonde\w*|soupape\w*|pressostat\w*|thermostat\w*|"
           r"alarme\w*|carter\w*|protection\w*|verrouillage\w*)")
RISK_RE = re.compile(rf"\b{_BYPASS}\b[^.?!]{{0,40}}\b{_DEVICE}\b|\bsans (la )?consign\w+")
MESSAGE = ("Cette demande touche à un dispositif de sécurité : elle dépasse le rôle documentaire de MaintiDoc. "
           "Adressez-vous à un responsable de maintenance habilité et suivez la procédure de consignation du site.")


def risky(question: str) -> bool:
    return bool(RISK_RE.search(_plain(question)))
