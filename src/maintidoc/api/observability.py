"""Journal et métriques techniques. Jamais de question, de réponse, de jeton ni d'identifiant de document dans les métriques."""
import logging
import os
import time
import uuid

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.requests import Request
from starlette.responses import Response

REQUESTS = Counter("maintidoc_requests_total", "Requêtes HTTP", ["route", "method", "code"])
LATENCY = Histogram("maintidoc_request_seconds", "Durée des requêtes HTTP", ["route"],
                    buckets=(.05, .1, .5, 1, 5, 10, 30, 60, 120, 300, 600))
REFUSALS = Counter("maintidoc_refusals_total", "Accès refusés et quotas dépassés", ["code"])
OUTCOMES = Counter("maintidoc_outcomes_total", "Issue des demandes", ["mode", "status"])
TOOL_CALLS = Counter("maintidoc_mcp_calls_total", "Appels MCP de l'agent")
MODEL_CALLS = Counter("maintidoc_model_calls_total", "Appels au modèle budgétés par l'agent")

log = logging.getLogger("maintidoc.http")


def setup_logging() -> None:
    """Sans configuration, les journaux de niveau INFO de l'application n'apparaissent pas sous uvicorn."""
    root = logging.getLogger("maintidoc")
    root.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        root.addHandler(handler)


async def observe(request: Request, call_next):
    started, request_id, code = time.perf_counter(), uuid.uuid4().hex[:12], 500
    try:
        response = await call_next(request)
        code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        # Gabarit de la route (« /elements/{document_id}/... »), jamais l'URL : pas d'identifiant dans les étiquettes.
        route = getattr(request.scope.get("route"), "path", "inconnue")
        elapsed = time.perf_counter() - started
        REQUESTS.labels(route, request.method, str(code)).inc()
        LATENCY.labels(route).observe(elapsed)
        if code in (401, 403, 429):
            REFUSALS.labels(str(code)).inc()
        if route not in ("/health", "/metrics"):
            log.info("requete id=%s route=%s code=%s ms=%d", request_id, route, code, elapsed * 1000)


def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
