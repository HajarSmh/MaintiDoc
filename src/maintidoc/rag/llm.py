from ..config import settings
from ..schemas import LLMOut


def strict_schema() -> dict:
    """Schéma JSON de LLMOut dont TOUS les champs sont obligatoires."""
    schema = LLMOut.model_json_schema()
    schema["required"] = list(schema["properties"])
    return schema


def make_llm(schema: dict | None = None):
    """LLM local via Ollama. Sortie contrainte par un schéma JSON (celui de LLMOut par défaut)."""
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_url,
        temperature=0,
        num_ctx=settings.llm_num_ctx,
        num_predict=settings.llm_max_tokens,
        format=schema or strict_schema(),
        client_kwargs={"timeout": settings.llm_timeout},
    )
