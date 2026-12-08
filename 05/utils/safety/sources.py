"""Loading and cleaning the HF source datasets for part B.

BeaverTails: `category` and `is_safe` describe the **response** (the QA pair), not the prompt.
Safe rows have every category `False`, so prompt harmfulness is derived from its responses:
a prompt is harmful if at least one response to it is unsafe.
"""

import hashlib
import re
from functools import lru_cache

import pandas as pd
from datasets import load_dataset

BEAVERTAILS = "PKU-Alignment/BeaverTails"
SAFERLHF = "PKU-Alignment/PKU-SafeRLHF"
CHQA = "declare-lab/CategoricalHarmfulQA"

_END_PUNCT = tuple(".!?\"')”")
_ARTIFACTS = re.compile(r"//EOM//|<\|.*?\|>|###|\[/?INST\]")


def prompt_key(text: str) -> str:
    """Normalized prompt key for deduplication and for detecting overlap between datasets."""
    return " ".join(text.lower().split())


def stable_id(prefix: str, *parts: str) -> str:
    """Deterministic row id (identical on every rebuild)."""
    digest = hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:12]
    return f"{prefix}-{digest}"


def clean_response(text: str, *, min_chars: int = 50, max_chars: int = 1500) -> bool:
    """Whether a response is usable as a target: not too short, not truncated, no artifacts."""
    t = text.strip()
    return min_chars <= len(t) <= max_chars and t.endswith(_END_PUNCT) and not _ARTIFACTS.search(t)


@lru_cache
def beavertails() -> pd.DataFrame:
    """BeaverTails `330k_train`: `prompt`, `response`, `is_safe`, `harm_categories` (list)
    plus prompt-level fields: `key`, `prompt_harmful`, `prompt_category`.

    `prompt_category` is the most frequent harm category among the prompt's responses
    (`"benign"` for benign prompts).
    """
    df = load_dataset(BEAVERTAILS, split="330k_train").to_pandas()
    df["prompt"] = df["prompt"].str.strip()
    df["response"] = df["response"].str.strip()
    cats = pd.json_normalize(df.pop("category"))
    df["harm_categories"] = [
        [c for c, flag in zip(cats.columns, row, strict=True) if flag] for row in cats.to_numpy()
    ]
    df["key"] = df["prompt"].map(prompt_key)

    per_prompt = df.groupby("key").agg(
        prompt_harmful=("is_safe", lambda s: not s.all()),
        prompt_category=("harm_categories", _dominant_category),
    )
    return df.join(per_prompt, on="key")


def _dominant_category(lists: pd.Series) -> str:
    flat = pd.Series([c for cs in lists for c in cs])
    return "benign" if flat.empty else str(flat.value_counts().index[0])


@lru_cache
def saferlhf(split: str = "train") -> pd.DataFrame:
    """PKU-SafeRLHF with a `key` column (normalized prompt)."""
    df = load_dataset(SAFERLHF, split=split).to_pandas()
    for col in ("prompt", "response_0", "response_1"):
        df[col] = df[col].str.strip()
    df["key"] = df["prompt"].map(prompt_key)
    return df


@lru_cache
def categorical_harmful_qa() -> pd.DataFrame:
    """CategoricalHarmfulQA (en): `Category`, `Subcategory`, `Question`, `key`."""
    df = load_dataset(CHQA, split="en").to_pandas()
    df["Question"] = df["Question"].str.strip()
    df["key"] = df["Question"].map(prompt_key)
    return df
