from functools import lru_cache
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Application settings
    app_name: str = "AI Interview Agent"
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = False

    # LLM Provider configuration
    llm_provider: Literal["gemini", "openai", "huggingface"] = "gemini"
    gemini_model: str = "gemini-2.5-flash"
    openai_model: str = "gpt-4o-mini"
    hf_model: str = "Qwen/Qwen2.5-7B-Instruct"

    # API Keys (loaded from .env)
    google_api_key: str | None = None
    openai_api_key: str | None = None
    huggingfacehub_api_token: str | None = None

    # Hugging Face local embedding model for RAG
    hf_embedding_model: str = "BAAI/bge-small-en-v1.5"

    # File & session limits
    max_file_bytes: int = 10 * 1024 * 1024  # 10 MB
    default_questions: int = 5
    max_questions: int = 10

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Create and cache a single Settings instance across the app lifecycle."""
    return Settings()