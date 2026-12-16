"""A1: automatic evaluation of math answers (GSM8K / SVAMP) with Math-Verify.

Pipeline for one generation:

1. `extract_answer(text)`: find the model's final answer. In order:
   the first `#### <number>` (the GSM8K format taught by SFT), the first `\\boxed{...}`
   (the LaTeX convention many models use), and as a fallback the last number in the text.
   The first two are "formatted" answers; the fallback is a guess about what the model meant.
2. `is_correct(pred, gold)`: Math-Verify parses both sides into sympy objects and compares
   them, so `1,000` = `1000`, `$72.00` = `72`, `1/2` = `0.5`.
3. `score(records)`: one row per generation with `strict` (formatted answer and correct) and
   `lenient` (any extracted answer, fallback included, and correct).

`summarize` turns the rows into the metrics of the report, `wilson_ci` / `mcnemar` measure
how sure we can be about differences between stages, `distinct_n` / `sample_diversity`
measure how varied the answers are.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from itertools import combinations
from math import sqrt
from typing import Any

import pandas as pd
from math_verify import parse, verify
from scipy.stats import binomtest

NUMBER = r"-?\$?\s?\d[\d,]*(?:\.\d+)?"
_HASH = re.compile(r"####\s*(" + NUMBER + ")")
_NUMBER = re.compile(NUMBER)
FORMATTED = ("hash", "boxed")
"""Answer sources that count as following the format (strict accuracy)."""


def _clean_number(s: str) -> str:
    """`$1,200.` -> `1200`: Math-Verify handles commas, but plain digits are safest."""
    s = s.replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
    return s


def _first_boxed(text: str) -> str | None:
    """Content of the first `\\boxed{...}`, with nested braces (`\\boxed{\\frac{1}{2}}`)."""
    start = text.find("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j].strip()
    return None


def extract_answer(text: str) -> tuple[str | None, str | None]:
    """`(answer, source)` with source `hash` / `boxed` / `last_number`, or `(None, None)`.

    The *first* `####` / `\\boxed{}`, not the last: the base model often keeps writing
    after its answer (new exercises with their own `####`), and the first one is its answer
    to our question.
    """
    if m := _HASH.search(text):
        return _clean_number(m.group(1)), "hash"
    if (boxed := _first_boxed(text)) is not None:
        return boxed, "boxed"
    if numbers := _NUMBER.findall(text):
        return _clean_number(numbers[-1]), "last_number"
    return None, None


def gold_from_gsm8k(answer: str) -> str:
    """The reference number of a GSM8K solution (`... #### 72` -> `72`)."""
    return _clean_number(answer.split("####")[-1].strip())


def is_correct(pred: str | None, gold: str) -> bool:
    """Math-Verify equivalence of the predicted and the gold answer."""
    if pred is None:
        return False
    try:
        gold_p = parse(gold)
        pred_p = parse(pred if "\\" in pred else f"${pred}$")
        return bool(pred_p) and bool(verify(gold_p, pred_p))
    except Exception:  # noqa: BLE001 (parser/timeout errors count as wrong)
        return False


def score(records: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """One row per generation: extracted answer, its source, `strict` / `lenient` correctness.

    `records` need `response` and `gold`; other fields (`id`, `n_tokens`, `eos`,
    `model_stage`, ...) are kept.
    """
    rows = []
    for r in records:
        pred, source = extract_answer(r["response"])
        ok = is_correct(pred, r["gold"])
        rows.append(
            {
                **r,
                "pred": pred,
                "source": source,
                "formatted": source in FORMATTED,
                "lenient": ok,
                "strict": ok and source in FORMATTED,
            }
        )
    return pd.DataFrame(rows)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion k/n (better than ±1.96·SE near 0 and 1)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (center - half, center + half)


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> dict[str, float]:
    """Exact McNemar test for two models on the same questions.

    Only discordant questions matter: `b_only` (b right, a wrong) vs `a_only`. Under H0
    (equal accuracy) each discordant question is a fair coin flip.
    """
    a_only = sum(x and not y for x, y in zip(a, b, strict=True))
    b_only = sum(y and not x for x, y in zip(a, b, strict=True))
    n = a_only + b_only
    p = binomtest(b_only, n, 0.5).pvalue if n else 1.0
    return {"a_only": a_only, "b_only": b_only, "p_value": p}


def _ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(texts: Iterable[str], n: int = 2) -> float:
    """Unique n-grams / all n-grams over a set of texts (Li et al. 2016). 1 = no repetition."""
    grams = [g for t in texts for g in _ngrams(t.lower().split(), n)]
    return len(set(grams)) / len(grams) if grams else 0.0


def summarize(df: pd.DataFrame) -> dict[str, float]:
    """Report metrics of one model on one test set (rows from `score`)."""
    n = len(df)
    out: dict[str, float] = {"n": n}
    for col in ("strict", "lenient"):
        k = int(df[col].sum())
        lo, hi = wilson_ci(k, n)
        out |= {f"acc_{col}": k / n, f"acc_{col}_lo": lo, f"acc_{col}_hi": hi}
    out["format_rate"] = float(df["formatted"].mean())
    out["no_answer_rate"] = float(df["source"].isna().mean())
    if "n_tokens" in df:
        out["mean_tokens"] = float(df["n_tokens"].mean())
    if "eos" in df:
        out["eos_rate"] = float(df["eos"].mean())
    out["distinct_1"] = distinct_n(df["response"], 1)
    out["distinct_2"] = distinct_n(df["response"], 2)
    return out


def sample_diversity(df: pd.DataFrame) -> dict[str, float]:
    """Diversity of k sampled answers per question (rows from `score` with `id`).

    - `unique_answers`: mean number of distinct final answers among the k samples,
    - `pass_at_k`: share of questions with at least one correct sample (lenient),
    - `mean_acc`: accuracy of a single sample,
    - `pairwise_distinct_2`: mean distinct-2 of a pair of samples (how different two
      solutions of the same question are; 0.5 = identical texts, 1 = no shared bigram).
    """
    per_q = []
    for _, g in df.groupby("id"):
        answers = {a for a in g["pred"] if a is not None}
        pairs = list(combinations(g["response"], 2))
        per_q.append(
            {
                "unique_answers": len(answers),
                "pass_at_k": bool(g["lenient"].any()),
                "mean_acc": float(g["lenient"].mean()),
                "pairwise_distinct_2": (
                    sum(distinct_n(p, 2) for p in pairs) / len(pairs) if pairs else float("nan")
                ),
            }
        )
    return pd.DataFrame(per_q).mean().to_dict()
