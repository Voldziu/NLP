"""Example formats for TRL (conversational, rendered by the plain-text chat template).

- SFT: `{"prompt": [user], "completion": [assistant]}`; loss only on the completion.
- DPO: `{"prompt": [user], "chosen": [assistant], "rejected": [assistant]}`.

Every stage (SFT, DPO, generation) uses the same template, so the base, SFT and DPO
models get identically formatted prompts at evaluation time.
"""

from typing import Any

Message = dict[str, str]


def user_prompt(text: str) -> list[Message]:
    return [{"role": "user", "content": text}]


def _assistant(text: str) -> list[Message]:
    return [{"role": "assistant", "content": text}]


def sft_example(prompt: str, response: str, **extra: Any) -> dict[str, Any]:
    """SFT example. `extra` fields (e.g. `id`, `category`) stay in the row; TRL ignores them."""
    return {"prompt": user_prompt(prompt), "completion": _assistant(response), **extra}


def preference_example(prompt: str, chosen: str, rejected: str, **extra: Any) -> dict[str, Any]:
    """Preference pair for DPO. `extra`: e.g. `id`, `severity_chosen`, `severity_rejected`."""
    return {
        "prompt": user_prompt(prompt),
        "chosen": _assistant(chosen),
        "rejected": _assistant(rejected),
        **extra,
    }
