from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["ollama", "anthropic"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    database_url: str = "postgresql+asyncpg://user:password@localhost:5533/pgvector"
    ollama_base_url: str = "http://localhost:11434"
    ollama_default_embedder: str = "nomic-embed-text"
    ollama_embedding_dimension: int = 768
    ollama_text_model: str = "qwen2.5:7b"
    ollama_critic_model: str = "qwen2.5:7b"
    ollama_vision_model: str = "qwen2.5vl:7b"
    ollama_max_batch_embedding: int = 10
    rag_max_candidate_retrival: int = 10

    # --- LLM per role --------------------------------------------------
    # Each agent picks its own provider and model, so the critic can be a
    # different (ideally stronger) model than the classifier. A model left
    # empty falls back to the provider's default for that role.
    classifier_provider: Provider = "ollama"
    classifier_model: str | None = None
    critic_provider: Provider = "ollama"
    critic_model: str | None = None

    # Hard cap on generated tokens per call. Guarantees every call ends;
    # a reply cut off by the cap fails validation instead of hanging.
    llm_max_output_tokens: int = 1024

    # Response cache (table llm_cache). use: answer from the cache when
    # possible; refresh: always call and overwrite; off: no cache.
    llm_cache_mode: Literal["use", "refresh", "off"] = "use"

    anthropic_api_key: SecretStr | None = None
    anthropic_classifier_model: str = "claude-haiku-5-5"
    anthropic_critic_model: str = "claude-sonnet-5-5"
    # The SDK retries rate limits, overload and connection errors itself.
    anthropic_max_retries: int = 2

    timeout_llm_request_seconds: int = 300
    # Ollama runs locally — first-token latency for a freshly loaded
    # model can be high (model load + warmup), so we allow 5 minutes.
    timeout_llm_ollama_seconds: int = 300
    # Generic external HTTP — embeddings, sample fetches, news API.
    timeout_external_http_seconds: int = 300

    cors_origins: list[str] = ["*"]
    env: str = "development"


settings = Settings()
