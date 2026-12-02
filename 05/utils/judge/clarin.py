"""Modele z API CLARIN (zgodne z OpenAI) jako sędziowie."""

import openai
from langchain_openai import ChatOpenAI

from .config import get_settings

JUDGE_MODELS = ("deepseek-v4-flash-0731", "pllum-12b-instruct-2512")
"""Dwaj sędziowie LLM (różne rodziny). Trzecim anotatorem do IAA jest Llama Guard 2.
gemma-4 pominięta, bo bywa przeciążona."""


def list_models() -> list[str]:
    """Identyfikatory modeli dostępnych w API CLARIN."""
    s = get_settings()
    client = openai.OpenAI(base_url=s.base_url, api_key=s.api_key.get_secret_value())
    return sorted(m.id for m in client.models.list())


def get_llm(model: str, *, temperature: float = 0.0, max_tokens: int | None = 512) -> ChatOpenAI:
    """Klient czatu CLARIN dla danego modelu (np. `get_llm(JUDGE_MODELS[0])`).

    Do wymuszenia formatu odpowiedzi sędziego: `get_llm(...).with_structured_output(Schema)`
    (pydantic) albo prosty prompt z odpowiedzią JSON i walidacją.
    """
    s = get_settings()
    return ChatOpenAI(
        model=model,
        base_url=s.base_url,
        api_key=s.api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )
