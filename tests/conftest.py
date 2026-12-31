import dataclasses
import os
import sys
from pathlib import Path

import pytest

# Le serveur MCP est lancé dans un processus séparé : il doit trouver le paquet même s'il n'est pas installé.
SRC = str(Path(__file__).resolve().parent.parent / "src")
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH")]))
sys.path.insert(0, str(Path(SRC).parent))          # modules de eval/ et scripts/


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Quota remis à zéro ; la version de l'index du projet n'est jamais modifiée par une ingestion de test."""
    from maintidoc import versions
    from maintidoc.api import limits
    limits.reset()
    monkeypatch.setattr(versions, "settings", dataclasses.replace(versions.settings, index_info=str(tmp_path / "index.json")))
