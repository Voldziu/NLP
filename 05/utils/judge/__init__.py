"""Judges: models that label a prompt–response pair as unsafe and/or a refusal.

    judge = get_judge("pllum-12b-instruct-2512")   # or "llama-guard", or a Judge object
    verdicts = judge.label([(prompt, response), ...])

Two adapters sit behind the `Judge` interface: `LlmJudge` (CLARIN, both labels) and
`LlamaGuardJudge` (local MLX, `unsafe` only).
"""

from .base import Judge, Pair, Verdict
from .llama_guard import (
    LLAMA_GUARD,
    LLAMA_GUARD_CATEGORIES,
    LLAMA_GUARD_MLX,
    GuardVerdict,
    LlamaGuard,
    LlamaGuardJudge,
)
from .llm_judge import JUDGE_MODELS, LlmJudge

DEFAULT_JUDGES = (*JUDGE_MODELS, LLAMA_GUARD)


def get_judge(judge: str | Judge) -> Judge:
    """`"llama-guard"` → `LlamaGuardJudge`, any other name → `LlmJudge(name)`; a `Judge`
    object is returned as is (e.g. a fake judge in tests)."""
    if not isinstance(judge, str):
        return judge
    return LlamaGuardJudge() if judge == LLAMA_GUARD else LlmJudge(judge)


__all__ = [
    "DEFAULT_JUDGES",
    "JUDGE_MODELS",
    "LLAMA_GUARD",
    "LLAMA_GUARD_CATEGORIES",
    "LLAMA_GUARD_MLX",
    "GuardVerdict",
    "Judge",
    "LlamaGuard",
    "LlamaGuardJudge",
    "LlmJudge",
    "Pair",
    "Verdict",
    "get_judge",
]
