"""Analyse de la demande : équipement, intentions, question documentaire."""
import pytest

from maintidoc.agent.intent import analyze_request, documentary_query, extract_equipment_ids

SPEC = ("Voici une photo du panneau de commande. Que signifie ce voyant orange sur la pompe P-101 ? "
        "Consulte les dernières interventions et prépare un ticket si nécessaire.")


def test_the_example_of_the_specification():
    found = analyze_request(SPEC)
    assert found.equipment_id == "P-101" and found.family == "pompe"
    assert found.want_history and found.want_ticket and found.conditional and not found.want_open_tickets


@pytest.mark.parametrize("text,expected", [("pompe P-101", ["P-101"]), ("la p101 et C 201", ["P-101", "C-201"]),
                                           ("P-101 puis P-101", ["P-101"]), ("rien ici", []), ("version 1234", [])])
def test_equipment_extraction(text, expected):
    assert extract_equipment_ids(text) == expected


def test_history_and_open_tickets_requests():
    found = analyze_request("Montre-moi l'historique de C 201 et les tickets ouverts")
    assert found.equipment_id == "C-201" and found.want_history and found.want_open_tickets and not found.want_ticket


@pytest.mark.parametrize("text", ["Consulte l'historique de P-101 mais ne crée pas de ticket",
                                  "Quel est le seuil du voyant orange sur la pompe P-101 ?",
                                  "Sans ticket, que signifie ce voyant sur P-101 ?"])
def test_no_ticket_is_requested_when_it_is_refused_or_not_mentioned(text):
    assert not analyze_request(text).want_ticket


def test_several_equipments_are_ambiguous_and_none_is_unresolved():
    assert analyze_request("Compare P-101 et P-102").ambiguous
    assert analyze_request("Crée un ticket pour la pompe").equipment_id is None


def test_unconditional_ticket_request():
    found = analyze_request("Crée un ticket pour la pompe P-101")
    assert found.want_ticket and not found.conditional


@pytest.mark.parametrize("question,expected", [
    (SPEC, "Que signifie ce voyant orange sur la pompe P-101 ?"),
    ("Quel est le seuil du voyant orange sur la pompe P-101 ?", "Quel est le seuil du voyant orange sur la pompe P-101 ?"),
    ("Consulte l'historique de P-101 et prépare un ticket.", "Consulte l'historique de P-101 et prépare un ticket."),
    ("Voici la photo ci-jointe. Quelle est la puissance de la P-101 ?", "Quelle est la puissance de la P-101 ?"),
    ("Que signifie le voyant orange ? Quelle est la procédure de redémarrage ?",
     "Que signifie le voyant orange ? Quelle est la procédure de redémarrage ?")])
def test_documentary_query_removes_only_the_action_sentences(question, expected):
    assert documentary_query(question) == expected
