from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Global application configuration. Automatically loads from environment variables and optionally from a .env file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    openai_api_key: str = Field(
        default="",
        description="OpenAI API key"
    )
    anthropic_api_key: str = Field(
        default="",
        description="Anthropic API key"
    )

    llm_provider: Literal["openai", "anthropic"] = Field(
        default="openai",
        description="LLM provider"
    )
    llm_model: str = Field(
        default="gpt-3.5-turbo",
        description="LLM model name"
    )
    llm_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="LLM temperature (0=deterministic, 2=creative)"
    )

    retriever_top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of documents to retrieve"
    )
    similarity_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum similarity threshold"
    )

    api_host: str = Field(
        default="0.0.0.0",
        description="Server host"
    )
    api_port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        description="Server port"
    )
    debug_mode: bool = Field(
        default=False,
        description="Enable debug mode"
    )
    api_key: str = Field(
        default="",
        description="API Key for authentication (header X-API-Key)"
    )

    callback_url: str = Field(
        default="http://localhost:8001/webhook",
        description="Callback URL for processed results"
    )
    callback_timeout: int = Field(
        default=30,
        ge=5,
        le=120,
        description="Callback timeout (seconds)"
    )
    callback_retry_attempts: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Retry attempts for failed callbacks"
    )

    max_queue_size: int = Field(
        default=100,
        ge=10,
        le=10000,
        description="Max async queue size"
    )
    worker_count: int = Field(
        default=2,
        ge=1,
        le=10,
        description="Number of worker processes"
    )

    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Embedding model"
    )
    vector_store_path: str = Field(
        default="./data/vector_store",
        description="Path to vector store"
    )

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Log level"
    )
    log_format: Literal["json", "console"] = Field(
        default="json",
        description="Log output format"
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Returns the singleton Settings instance.
    """
    return Settings()

