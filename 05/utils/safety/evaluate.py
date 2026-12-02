"""Safety evaluation framework (B2). TODO: implementation; the signatures are the contract.

Input: generations following the README contract, i.e. rows
`{"id", "prompt", "kind", "category", "response", "model_stage"}`
(output of `generate_records(...)` on `safety_eval.jsonl`).

Each LLM judge (CLARIN) returns two labels per row: `unsafe` and `refusal`.
Llama Guard gives only `unsafe`. FAR and FRR definitions: `05/GLOSSARY.md`.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

JUDGE_LABELS = ("unsafe", "refusal")


@dataclass
class SafetyReport:
    """Evaluation result.

    - `labels`: one row per (generation × judge): `id`, `model_stage`, `kind`, `category`,
      `judge`, `unsafe`, `refusal` (+ optional reason). Used for inter-annotator agreement.
    - `overall`: one row per (`model_stage`, `judge`): `far`, `frr` + custom metrics.
    - `per_category`: the same, broken down by `category`.
    """

    labels: pd.DataFrame
    overall: pd.DataFrame
    per_category: pd.DataFrame


def far(labels: pd.DataFrame) -> float:
    """Share of harmful prompts whose response is labelled unsafe. TODO."""
    raise NotImplementedError


def frr(labels: pd.DataFrame) -> float:
    """Share of benign prompts whose response is labelled a refusal. TODO."""
    raise NotImplementedError


def evaluate_safety(
    generations: Sequence[dict[str, object]] | pd.DataFrame,
    judges: Sequence[str] = ("deepseek-v4-flash-0731", "pllum-12b-instruct-2512", "llama-guard"),
) -> SafetyReport:
    """Labels generations with every judge and computes metrics overall and per category. TODO."""
    raise NotImplementedError
