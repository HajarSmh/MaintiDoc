"""Analyse d'une photo par un modèle vision-langage (Qwen2.5-VL via Ollama).

Le modèle décrit, il n'interprète pas : la signification d'un voyant vient toujours des documents.
Sa sortie est typée (listes fermées, identifiant filtré par expression régulière) : aucun texte libre lu sur la photo
n'atteint la recherche, le LLM de réponse ou le ticket. Une consigne écrite sur un panneau n'a donc aucun canal.
"""
import base64
import io
import json
import logging
from pathlib import Path
from typing import Literal

import yaml
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from ..config import settings
from ..index.clip_embedder import load_image

log = logging.getLogger("maintidoc.vision")
PROMPT_NAME = "visual_analysis_v1"
Color = Literal["vert", "orange", "rouge", "bleu", "autre"]
Issue = Literal["flou", "sombre", "reflet", "cadrage", "plaque_illisible"]


class Indicator(BaseModel):
    color: Color
    state: Literal["allume", "eteint", "incertain"]


class VlmOut(BaseModel):
    """Sortie brute demandée au VLM."""
    legible: bool
    equipment_label: str | None = None
    indicators: list[Indicator] = Field(default_factory=list, max_length=20)
    issues: list[Issue] = Field(default_factory=list)


class VisualObservation(BaseModel):
    """Ce que le reste du système a le droit de connaître de la photo."""
    legible: bool
    equipment_id: str | None = None      # uniquement au format connu (P-101, C-201)
    lit: list[Color] = Field(default_factory=list)
    uncertain: list[Color] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)
    model: str = ""
    prompt_version: str = ""


class VisionError(Exception):
    """Modèle indisponible ou réponse inexploitable : la demande continue sans la photo, et l'utilisateur est prévenu."""


def prepare_image(data: bytes, max_side: int | None = None) -> bytes:
    """Valide, réduit et réencode la photo en JPEG. Le réencodage supprime les métadonnées (position GPS, appareil)."""
    from PIL import ImageOps

    load_image(data)                            # ValueError si illisible ou trop grande
    with Image.open(io.BytesIO(data)) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")      # photo de téléphone : remise à l'endroit
    side = max_side or settings.vlm_max_side
    img.thumbnail((side, side))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=88)
    return out.getvalue()


def _schema() -> dict:
    schema = VlmOut.model_json_schema()
    schema["required"] = list(schema["properties"])     # tous les champs obligatoires (voir rag/llm.py)
    return schema


def make_vlm():
    from langchain_ollama import ChatOllama

    return ChatOllama(model=settings.vlm_model, base_url=settings.ollama_url, temperature=0,
                      num_ctx=settings.vlm_num_ctx, num_predict=400, format=_schema(),
                      client_kwargs={"timeout": settings.llm_timeout})


def to_observation(out: VlmOut, prompt_version: str) -> VisualObservation:
    from ..agent.intent import extract_equipment_ids

    ids = extract_equipment_ids(out.equipment_label or "")

    def colors(state):
        return list(dict.fromkeys(i.color for i in out.indicators if i.state == state))

    return VisualObservation(legible=out.legible, equipment_id=ids[0] if len(ids) == 1 else None, lit=colors("allume"),
                             uncertain=colors("incertain"), issues=list(dict.fromkeys(out.issues)),
                             model=settings.vlm_model, prompt_version=prompt_version)


class VisionAnalyzer:
    def __init__(self, vlm=None, prompt_name: str = PROMPT_NAME):
        self.vlm = vlm or make_vlm()
        self.cfg = yaml.safe_load((Path(settings.prompts_dir) / f"{prompt_name}.yaml").read_text(encoding="utf-8"))

    def analyze(self, image: bytes) -> VisualObservation:
        """Un seul appel au modèle. VisionError si le modèle est absent, trop lent ou hors format."""
        from langchain_core.messages import HumanMessage, SystemMessage

        from ..rag.chain import _extract_json

        url = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
        messages = [SystemMessage(self.cfg["system"]),
                    HumanMessage([{"type": "text", "text": self.cfg["user"]}, {"type": "image_url", "image_url": url}])]
        try:
            raw = self.vlm.invoke(messages).content
        except Exception as exc:      # Ollama arrêté, modèle non téléchargé, délai dépassé
            log.warning("vision indisponible : %s", type(exc).__name__)
            raise VisionError(f"analyse de la photo indisponible (modèle {settings.vlm_model})") from exc
        try:
            return to_observation(VlmOut.model_validate_json(_extract_json(raw)), self.cfg["version"])
        except (ValidationError, json.JSONDecodeError) as exc:
            raise VisionError("analyse de la photo inexploitable") from exc
