import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # --- index ---
    qdrant_url: str | None = os.getenv("QDRANT_URL")
    qdrant_path: str = os.getenv("QDRANT_PATH", "./qdrant_local")
    collection: str = os.getenv("COLLECTION", "maintidoc_text")
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
    # --- images (CLIP) ---
    enable_images: bool = os.getenv("ENABLE_IMAGES", "1") == "1"
    image_collection: str = os.getenv("IMAGE_COLLECTION", "maintidoc_images")
    clip_image_model: str = os.getenv("CLIP_IMAGE_MODEL", "clip-ViT-B-32")
    clip_text_model: str = os.getenv("CLIP_TEXT_MODEL", "sentence-transformers/clip-ViT-B-32-multilingual-v1")
    image_top_k: int = int(os.getenv("IMAGE_TOP_K", "2"))
    image_min_score: float = float(os.getenv("IMAGE_MIN_SCORE", "0.0"))   # à calibrer
    image_weight: float = float(os.getenv("IMAGE_WEIGHT", "1.0"))          # poids de l'image dans la fusion RRF
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "8"))
    max_image_pixels: int = int(os.getenv("MAX_IMAGE_PIXELS", "25000000"))
    # --- ingestion ---
    ocr_lang: str = os.getenv("OCR_LANG", "fra")
    figures_dir: str = os.getenv("FIGURES_DIR", "./data/figures")
    chunk_max_chars: int = int(os.getenv("CHUNK_MAX_CHARS", "1000"))
    min_native_chars: int = int(os.getenv("MIN_NATIVE_CHARS", "40"))
    # --- génération (Ollama local) ---
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    llm_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    llm_timeout: float = float(os.getenv("LLM_TIMEOUT", "300"))
    llm_num_ctx: int = int(os.getenv("LLM_NUM_CTX", "4096"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "512"))
    answer_prompt: str = os.getenv("ANSWER_PROMPT", "answer_v1")            # retour arrière : changer cette valeur
    evidence_check: bool = os.getenv("EVIDENCE_CHECK", "0") == "1"         # 2e lecture par le LLM (coûteuse sur CPU)
    # --- analyse de photo (VLM) ---
    enable_vlm: bool = os.getenv("ENABLE_VLM", "1") == "1"
    vlm_model: str = os.getenv("VLM_MODEL", "qwen2.5vl:3b")                # sur GPU 24 Go : qwen2.5vl:7b
    vlm_num_ctx: int = int(os.getenv("VLM_NUM_CTX", "4096"))
    vlm_max_side: int = int(os.getenv("VLM_MAX_SIDE", "896"))              # côté maximal de l'image, en pixels
    # --- reranker (vide = désactivé) : nom Hugging Face ou dossier local du modèle adapté ---
    reranker_model: str = os.getenv("RERANKER_MODEL", "")
    rerank_candidates: int = int(os.getenv("RERANK_CANDIDATES", "20"))
    # --- recherche / abstention ---
    top_k: int = int(os.getenv("TOP_K", "5"))
    min_score: float = float(os.getenv("MIN_SCORE", "0.62"))   # question sans équipement nommé
    # Équipement nommé ET présent dans les passages : seuil plus bas, passages des autres équipements écartés (0 = désactivé)
    min_score_equipment: float = float(os.getenv("MIN_SCORE_EQUIPMENT", "0.50"))
    equipment_candidates: int = int(os.getenv("EQUIPMENT_CANDIDATES", "20"))
    # --- maintenance (serveur MCP) et agent ---
    maintenance_db: str = os.getenv("MAINTENANCE_DB", "data/maintenance.db")
    approval_ttl_s: int = int(os.getenv("APPROVAL_TTL_S", "900"))          # validité d'une approbation
    mcp_timeout_s: float = float(os.getenv("MCP_TIMEOUT_S", "30"))
    max_mcp_calls: int = int(os.getenv("MAX_MCP_CALLS", "3"))              # budget du cadrage : 3 par demande
    max_llm_calls: int = int(os.getenv("MAX_LLM_CALLS", "6"))              # budget du cadrage : 6 par demande
    max_auto_seconds: float = float(os.getenv("MAX_AUTO_SECONDS", "600"))  # cible sur GPU : 60 s
    max_draft_edits: int = int(os.getenv("MAX_DRAFT_EDITS", "3"))
    # --- API ---
    users_file: str = os.getenv("USERS_FILE", "data/users.yaml")
    prompts_dir: str = os.getenv("PROMPTS_DIR", "prompts")
    index_info: str = os.getenv("INDEX_INFO", "data/index_info.json")      # version de l'index, écrite à l'ingestion
    quota_per_hour: int = int(os.getenv("QUOTA_PER_HOUR", "60"))           # demandes au modèle par utilisateur


settings = Settings()
