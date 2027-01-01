# Déploiement avec Docker Compose

Prévu pour une seule machine. L'image a été construite (2,6 Go) ; l'API et l'interface ont été démarrées dans des conteneurs isolés. La pile
complète, avec Qdrant, Ollama et les modèles téléchargés dans Docker, n'a pas encore été lancée. Prévoir plus de 10 Go de téléchargement.

## Première installation

```powershell
Copy-Item .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"      # à coller dans .env : MAINTIDOC_APPROVAL_SECRET

docker compose build
docker compose --profile preparation run --rm modeles         # modèles Ollama
docker compose --profile preparation run --rm preparation     # modèles Hugging Face, index, base fictive
docker compose up -d
```

Interface : <http://localhost:8501>. L'index est reconstruit dans Docker : celui du mode local n'est pas réutilisé.
Sous Linux, le dossier `data` doit être modifiable par l'utilisateur 1000.

Bot Telegram : renseigner `TELEGRAM_BOT_TOKEN` et `TELEGRAM_LINKS`, puis `docker compose --profile telegram up -d`.

## Réseau

| Service | Accès à Internet | Port publié |
|---|---|---|
| api, ollama, qdrant | aucun | aucun |
| ui | oui | 8501, depuis cette machine seulement |
| telegram | oui (API Telegram) | aucun |
| modeles, preparation | oui, le temps du téléchargement | aucun |

## GPU de 24 Go

Dans `.env` : `VLM_MODEL=qwen2.5vl:7b` et `MAX_AUTO_SECONDS=60`. Puis ajouter au service `ollama` :

```yaml
    deploy:
      resources:
        reservations:
          devices: [{driver: nvidia, count: 1, capabilities: [gpu]}]
```

L'hypothèse du cadrage (24 Go pour une requête à la fois) reste à vérifier par une mesure.

## Surveillance

```powershell
docker compose ps
docker compose logs -f api
docker compose exec api python -c "import urllib.request as u; print(u.urlopen('http://localhost:8000/metrics').read().decode())"
```

| Mesure | À surveiller |
|---|---|
| `maintidoc_requests_total{code="5.."}` | erreurs |
| `maintidoc_request_seconds` | latence par route |
| `maintidoc_refusals_total` | accès refusés (401, 403) et quotas dépassés (429) |
| `maintidoc_outcomes_total` | part d'abstentions et de demandes de précision |
| `maintidoc_model_calls_total` | consommation du modèle |

## Retour à la version précédente

| Régression | Action |
|---|---|
| Réponses | remettre `ANSWER_PROMPT` ou `OLLAMA_MODEL`, puis `docker compose up -d` |
| Abstentions ou réponses sur un équipement nommé | `MIN_SCORE_EQUIPMENT=0` pour revenir au seuil unique, puis `docker compose up -d` |
| Classement | vider `RERANKER_MODEL`, puis `docker compose up -d` |
| Code | `git checkout <commit>`, puis `docker compose build` et `docker compose up -d` |
| Index | restaurer le corpus, puis relancer `preparation` |

Avant et après : noter `GET /version` et rejouer `python eval/run_scenarios.py`. L'API n'étant pas publiée par Docker, lancer cette
évaluation en mode local.
