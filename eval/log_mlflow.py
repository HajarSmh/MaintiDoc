"""Enregistre les résultats d'évaluation présents dans eval/ comme une exécution MLflow, avec leurs versions.

    pip install -e ".[mlops]"
    python eval/log_mlflow.py --name reranker-v1
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import argparse
import json
import os
import re
from pathlib import Path

from maintidoc.config import settings
from maintidoc.versions import index_version


def flatten(value, prefix="") -> dict[str, float]:
    """Nombres d'un JSON imbriqué -> {chemin: valeur}, noms limités aux caractères acceptés par MLflow."""
    if isinstance(value, bool):
        return {}
    if isinstance(value, (int, float)):
        return {re.sub(r"[^\w./ -]", "_", prefix): float(value)}
    if isinstance(value, dict):
        return {k2: v2 for k, v in value.items() for k2, v2 in flatten(v, f"{prefix}.{k}" if prefix else str(k)).items()}
    return {}


SOURCES = {"results_retrieval.json": ("recherche", ("summary", "recall_by_kind")),
           "results_images.json": ("images", ("text_to_image", "image_to_image")),
           "results_rerank.json": ("reranker", ("results", "rerank_ms")),
           "results_scenarios.json": ("scenarios", ("summary",)),
           "results_scenarios_sans_photo.json": ("scenarios_sans_photo", ("summary",))}


def collect(folder: Path) -> tuple[dict[str, float], list[Path]]:
    metrics, files = {}, []
    for name, (label, keys) in SOURCES.items():
        path = folder / name
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            metrics |= flatten({k: data[k] for k in keys if k in data}, label)
            files.append(path)
    return metrics, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--folder", type=Path, default=Path("eval"))
    ap.add_argument("--uri", default="sqlite:///mlflow.db")
    a = ap.parse_args()

    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")       # aucune donnée d'usage envoyée à l'extérieur
    import mlflow
    metrics, files = collect(a.folder)
    if not files:
        raise SystemExit("Aucun fichier results_*.json : lancez d'abord une évaluation.")
    mlflow.set_tracking_uri(a.uri)
    mlflow.set_experiment("maintidoc")
    with mlflow.start_run(run_name=a.name):
        mlflow.log_params(dict(llm=settings.llm_model, vlm=settings.vlm_model, embeddings=settings.embed_model,
                               reranker=settings.reranker_model or "aucun", prompt=settings.answer_prompt,
                               index=index_version(), min_score=settings.min_score, top_k=settings.top_k))
        mlflow.log_metrics(metrics)
        for f in files:
            mlflow.log_artifact(str(f))
    print(f"{len(metrics)} mesures enregistrées depuis {', '.join(f.name for f in files)}")


if __name__ == "__main__":
    main()
