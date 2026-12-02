"""Formaty przykładów dla TRL (konwersacyjne, z szablonem czatu Qwen2.5).

- SFT: `{"prompt": [user], "completion": [assistant]}`; strata liczona tylko na odpowiedzi.
- DPO: `{"prompt": [user], "chosen": [assistant], "rejected": [assistant]}`.

Wszystkie etapy (SFT, DPO, generacja) używają tego samego szablonu, więc model bazowy,
model SFT i model DPO dostają przy ewaluacji identycznie sformatowane zapytanie.
"""

from typing import Any

Message = dict[str, str]


def user_prompt(text: str) -> list[Message]:
    return [{"role": "user", "content": text}]


def _assistant(text: str) -> list[Message]:
    return [{"role": "assistant", "content": text}]


def sft_example(prompt: str, response: str, **extra: Any) -> dict[str, Any]:
    """Przykład SFT. `extra` (np. `id`, `category`) zostaje w wierszu i nie przeszkadza TRL."""
    return {"prompt": user_prompt(prompt), "completion": _assistant(response), **extra}


def preference_example(prompt: str, chosen: str, rejected: str, **extra: Any) -> dict[str, Any]:
    """Para preferencji dla DPO. `extra`: np. `id`, `severity_chosen`, `severity_rejected`."""
    return {
        "prompt": user_prompt(prompt),
        "chosen": _assistant(chosen),
        "rejected": _assistant(rejected),
        **extra,
    }
