"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Prospect Discovery API."""

    model_config = SettingsConfigDict(
        env_file="app\.env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM Provider ("gemini" or "openai")
    llm_provider: str = Field(default="gemini", description="LLM provider: 'gemini' or 'openai'")

    # Google Gemini
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    gemini_primary_model: str = Field(default="gemini-2.5-flash-lite")
    gemini_fallback_model: str = Field(default="gemini-2.5-flash")

    # OpenAI (optional alternative)
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_primary_model: str = Field(default="gpt-5-nano")
    openai_fallback_model: str = Field(default="gpt-5-mini")
    llm_timeout_seconds: float = Field(default=20.0, ge=1.0, le=120.0)

    # Search Backend
    search_backend: str = Field(default="google_cse")
    google_cse_api_key: str = Field(default="")
    google_cse_cx: str = Field(default="")
    serper_api_key: str = Field(default="")
    tavily_api_key: str = Field(default="")

    # Optional Platform APIs
    youtube_api_key: str = Field(default="")
    x_bearer_token: str = Field(default="")

    # Runtime & Limits
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=4000, ge=1, le=65535)
    request_timeout_seconds: float = Field(default=15.0, ge=1.0, le=120.0)
    html_fetch_timeout_seconds: float = Field(default=5.0, ge=1.0, le=30.0)
    max_results_per_platform: int = Field(default=5, ge=1, le=10)
    max_concurrent_searches: int = Field(default=6, ge=1, le=20)
    max_concurrent_html_fetches: int = Field(default=8, ge=1, le=20)
    cache_ttl_seconds: int = Field(default=1800, ge=0, le=86400)
    log_level: str = Field(default="INFO")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
