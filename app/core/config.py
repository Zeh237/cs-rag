import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings:
    ES_HOST: str = os.getenv("ES_HOST", "http://localhost:9200")
    ES_USER: str = os.getenv("ES_USER", "elastic")
    ES_PASSWORD: str = os.getenv("ES_PASSWORD", "password")
    INDEX_NAME: str = os.getenv("INDEX_NAME", "csc_notes")

    NOTES_DIR: str = os.getenv("NOTES_DIR", "./csc_notes")
    NOTES_MANIFEST: str = os.path.join(NOTES_DIR, "library_metadata.json")

    LLM_API_BASE: str = os.getenv("LLM_API_BASE", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "")

    VISION_LLM_MODEL: str = os.getenv("VISION_LLM_MODEL", "")
    VLM_SOURCE: str = os.getenv("VLM_SOURCE", "local")
    VISION_API_BASE: str = os.getenv(
        "VISION_API_BASE", "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    VISION_API_MODEL: str = os.getenv("VISION_API_MODEL", "gemini-2.5-flash")
    VISION_API_MODELS: str = os.getenv("VISION_API_MODELS", "")
    VISION_API_DISABLE_REASONING: bool = os.getenv(
        "VISION_API_DISABLE_REASONING", "false"
    ).lower() in ("1", "true", "yes")
    VLM_DPI: int = int(os.getenv("VLM_DPI", os.getenv("RESEARCH_DPI", "110")))
    VLM_CONTEXT_CHARS: int = int(os.getenv("VLM_CONTEXT_CHARS", "2000"))
    VISION_API_KEY: str = os.getenv("VISION_API_KEY", "")
    ZAI_API_KEY: str = os.getenv("ZAI_API_KEY", "")
    ZHIPU_API_KEY: str = os.getenv("ZHIPU_API_KEY", "")
    HF_TOKEN: str = os.getenv("HF_TOKEN", "")
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    VLM_API_DELAY: float = float(os.getenv("VLM_API_DELAY", "0"))
    RESEARCH_MAX_PAGES: int = int(os.getenv("RESEARCH_MAX_PAGES", "12"))
    RESEARCH_DPI: int = int(os.getenv("RESEARCH_DPI", "110"))
    RESEARCH_SEED_WINDOW: int = int(os.getenv("RESEARCH_SEED_WINDOW", "1"))
    RESEARCH_TOP_K_DOCS: int = int(os.getenv("RESEARCH_TOP_K_DOCS", "1"))
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "google/embeddinggemma-2")

    REDIS_HOST: str = os.getenv("REDIS_HOST", "redis://localhost:6379/")
    REDIS_PASSWORD: str = os.getenv("REDIS_PASSWORD", "")

    SECRET_KEY: str = os.getenv("SECRET_KEY", "change-me-in-production")
    ALGORITHM: str = "HS256"

    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./rag.db")

    BLINDEVAL_INDEXES: str = os.getenv(
        "BLINDEVAL_INDEXES",
        "csc_notes_fixed,csc_notes_recursive,csc_notes_semantic,csc_notes_document,csc_notes_hierarchical",
    )
    BLINDEVAL_PIPELINE: str = os.getenv("BLINDEVAL_PIPELINE", "hybrid")
    BLINDEVAL_PER_INDEX: int = int(os.getenv("BLINDEVAL_PER_INDEX", "1"))

    JUDGE_API_BASE: str = os.getenv("JUDGE_API_BASE", "")
    JUDGE_API_KEY: str = os.getenv("JUDGE_API_KEY", "")
    JUDGE_MODEL: str = os.getenv("JUDGE_MODEL", "")


settings = Settings()
