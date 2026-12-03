from ..config import settings
from ..schemas import LLMOut


def strict_schema() -> dict:
    """Schéma JSON de LLMOut dont TOUS les champs sont obligatoires.

    Avec des champs facultatifs, qwen2.5:3b omettait `sources` (la réponse était juste mais sans référence,
    donc écartée). La sortie contrainte l'oblige maintenant à écrire le champ.
    """
    schema = LLMOut.model_json_schema()
    schema["required"] = list(schema["properties"])
    return schema


def make_llm():
    """LLM local via Ollama. La sortie est contrainte par le schéma JSON de LLMOut."""
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_url,
        temperature=0,
        num_ctx=settings.llm_num_ctx,
        num_predict=settings.llm_max_tokens,
        format=strict_schema(),
        client_kwargs={"timeout": settings.llm_timeout},
    )