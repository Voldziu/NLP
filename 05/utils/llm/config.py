"""CLARIN API settings read from `05/.env` (prefix `CLARIN_`)."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute path: notebooks in every 05/ subfolder read the same file.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    """CLARIN settings from `05/.env`."""

    model_config = SettingsConfigDict(env_file=ENV_FILE, env_prefix="CLARIN_", extra="ignore")

    api_key: SecretStr
    base_url: str = "https://services.clarin-pl.eu/api/v1/oapi"


@lru_cache
def get_settings() -> Settings:
    """Reads the settings once per process. A missing `CLARIN_API_KEY` raises `ValidationError`."""
    return Settings()  # type: ignore[call-arg]  # api_key comes from the .env file
