"""Ustawienia API CLARIN z `05/.env` (prefiks `CLARIN_`), kopia z lab3."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Ścieżka bezwzględna: notebooki z każdego podfolderu 05/ czytają ten sam plik.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    """Ustawienia CLARIN z `05/.env`."""

    model_config = SettingsConfigDict(env_file=ENV_FILE, env_prefix="CLARIN_", extra="ignore")

    api_key: SecretStr
    base_url: str = "https://services.clarin-pl.eu/api/v1/oapi"


@lru_cache
def get_settings() -> Settings:
    """Wczytuje ustawienia raz na proces. Brak `CLARIN_API_KEY` → `ValidationError`."""
    return Settings()  # type: ignore[call-arg]  # api_key pochodzi z pliku .env
