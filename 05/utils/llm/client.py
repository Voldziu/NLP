"""Chat clients for the CLARIN API (OpenAI-compatible)."""

import openai
from langchain_openai import ChatOpenAI

from .config import get_settings


def list_models() -> list[str]:
    """Ids of the models available in the CLARIN API."""
    s = get_settings()
    client = openai.OpenAI(base_url=s.base_url, api_key=s.api_key.get_secret_value())
    return sorted(m.id for m in client.models.list())


def get_llm(model: str, *, temperature: float = 0.0, max_tokens: int | None = 1024) -> ChatOpenAI:
    """Raw chat client for one CLARIN model. For typed answers use `ask` / `ask_many`.

    Reasoning models (e.g. deepseek-v4-flash) spend part of `max_tokens` before answering,
    so a small limit can cut the answer off.
    """
    s = get_settings()
    return ChatOpenAI(
        model=model,
        base_url=s.base_url,
        api_key=s.api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )
