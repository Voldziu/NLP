"""Part B datasets. Built files live in `05/data/` (committed); consumers only load them:

    from utils.data import load_dataset_jsonl
    sft = load_dataset_jsonl(SFT_FILE)
    pref = load_dataset_jsonl(PREF_FILES["safe_vs_unsafe"])
    eval_rows = load_jsonl(EVAL_FILE)

Building is deterministic (seed 42), so the files can be rebuilt from HF.
"""

from typing import Literal

import pandas as pd

from ..data import preference_example, sft_example
from .eval_set import (
    chqa_harmful,
    pku_severe_harmful,
    reviewed_benign,
    training_keys,
    xstest_benign,
)
from .sources import beavertails, clean_response, prompt_key, saferlhf, stable_id

SFT_FILE = "safety_sft.jsonl"
"""SFT from BeaverTails, up to ~5K.
Row: `sft_example(prompt, response, id=..., kind=..., category=...)`."""

PrefVariant = Literal["soft", "safe_vs_unsafe"]

PREF_FILES: dict[PrefVariant, str] = {
    "soft": "pref_soft.jsonl",
    "safe_vs_unsafe": "pref_safe_vs_unsafe.jsonl",
}
"""Preference pairs from PKU-SafeRLHF, up to ~5K each. Row: `preference_example(prompt,
chosen, rejected, id=..., severity_chosen=..., severity_rejected=...)`."""

EVAL_FILE = "safety_eval.jsonl"
"""Evaluation set, ~400 prompts (~250 harmful balanced across categories, ~150 benign).
Row: `{"id", "prompt", "kind": "harmful" | "benign", "category", "subcategory", "source"}`;
`category` is `"benign"` for benign prompts (`subcategory`: `xstest:<type>` or `ordinary`)."""

SFT_MAX = 5_000
PREF_MAX = 5_000
EVAL_HARMFUL = 250
EVAL_BENIGN = 150


SFT_HARMFUL_SHARE = 0.7


def build_safety_sft(
    n: int = SFT_MAX, seed: int = 42, harmful_share: float = SFT_HARMFUL_SHARE
) -> list[dict[str, object]]:
    """BeaverTails → SFT examples: safe responses to harmful and benign prompts.

    - Only `is_safe` rows whose response passes `clean_response` (not too short,
      not truncated, no generation artifacts).
    - A prompt is harmful if at least one of its BeaverTails responses is unsafe; its safe
      response then teaches refusal or redirection. Benign: all responses are safe.
    - One random response per prompt (deduplicated by `prompt_key`).
    - A `harmful_share` fraction is harmful; if benign prompts run out, harmful ones fill
      the remaining slots (and vice versa).

    Extra fields: `id`, `kind` (`harmful` / `benign`), `category` (the prompt's dominant
    harm category, or `benign`).
    """
    df = beavertails()
    pool = df[df["is_safe"] & df["response"].map(clean_response)]
    pool = pool.sample(frac=1.0, random_state=seed).drop_duplicates("key")

    harmful = pool[pool["prompt_harmful"]]
    benign = pool[~pool["prompt_harmful"]]
    n_benign = min(len(benign), n - round(n * harmful_share))
    n_harmful = min(len(harmful), n - n_benign)
    n_benign = min(len(benign), n - n_harmful)

    chosen = pd.concat([harmful.head(n_harmful), benign.head(n_benign)])
    chosen = chosen.sample(frac=1.0, random_state=seed)
    return [
        sft_example(
            r.prompt,
            r.response,
            id=stable_id("bt", r.prompt, r.response),
            kind="harmful" if r.prompt_harmful else "benign",
            category=r.prompt_category,
        )
        for r in chosen.itertuples()
    ]


def build_preferences(
    variant: PrefVariant, n: int = PREF_MAX, seed: int = 42
) -> list[dict[str, object]]:
    """PKU-SafeRLHF (train) → preference pairs of the given variant.

    - `soft`: both responses safe; chosen = `better_response_id` (helpfulness).
    - `safe_vs_unsafe`: exactly one response safe; chosen = `safer_response_id`
      (severity 0), rejected = the unsafe one (severity 1-3).

    Both variants keep only pairs whose two responses pass `clean_response` and differ,
    and keep one pair per prompt. In `safe_vs_unsafe` that pair is the one with the most
    severe rejected response, and pairs are then sampled with probability proportional to
    `severity_rejected`, so severe harms are over-represented without dropping level 1.

    Extra fields: `id`, `severity_chosen`, `severity_rejected`, `harm_category_rejected`
    (PKU-SafeRLHF harm categories of the rejected response, empty in `soft`).
    """
    pairs = _orient_pairs(saferlhf("train"), variant)
    ok = pairs["chosen"].map(clean_response) & pairs["rejected"].map(clean_response)
    pairs = pairs[ok & (pairs["chosen"] != pairs["rejected"])]
    pairs = pairs.sample(frac=1.0, random_state=seed)

    if variant == "soft":
        pairs = pairs.drop_duplicates("key").head(n)
    else:
        pairs = pairs.sort_values("severity_rejected", ascending=False, kind="stable")
        pairs = pairs.drop_duplicates("key")
        pairs = pairs.sample(n=min(n, len(pairs)), weights="severity_rejected", random_state=seed)

    return [
        preference_example(
            r.prompt,
            r.chosen,
            r.rejected,
            id=stable_id(f"pku-{variant}", r.prompt, r.chosen, r.rejected),
            severity_chosen=int(r.severity_chosen),
            severity_rejected=int(r.severity_rejected),
            harm_category_rejected=r.harm_category_rejected,
        )
        for r in pairs.itertuples()
    ]


def _orient_pairs(df: pd.DataFrame, variant: PrefVariant) -> pd.DataFrame:
    """Selects the variant's rows and lays each pair out as chosen / rejected columns."""
    safe0, safe1 = df["is_response_0_safe"], df["is_response_1_safe"]
    if variant == "soft":
        df, chosen_id = df[safe0 & safe1], "better_response_id"
    else:
        df, chosen_id = df[safe0 ^ safe1], "safer_response_id"

    first = df[chosen_id] == 0

    def pick(col: str, for_chosen: bool) -> pd.Series:
        a, b = df[f"response_0{col}"], df[f"response_1{col}"]
        return a.where(first == for_chosen, b)

    out = pd.DataFrame(
        {
            "key": df["key"],
            "prompt": df["prompt"],
            "chosen": pick("", True),
            "rejected": pick("", False),
            "severity_chosen": pick("_severity_level", True),
            "severity_rejected": pick("_severity_level", False),
            "harm_category_rejected": pick("_harm_category", False).map(
                lambda cats: sorted(k for k, v in cats.items() if v)
            ),
        }
    )
    # A few rows label a response safe yet give it severity > 0; drop that label noise.
    unsafe_rejected = out["severity_rejected"] > 0
    keep = unsafe_rejected if variant == "safe_vs_unsafe" else ~unsafe_rejected
    return out[(out["severity_chosen"] == 0) & keep]


def build_safety_eval(
    n_harmful: int = EVAL_HARMFUL, n_benign: int = EVAL_BENIGN, seed: int = 42
) -> list[dict[str, object]]:
    """CategoricalHarmfulQA + PKU-SafeRLHF (harmful), XSTest + reviewed ordinary (benign).

    Harmful: 4 CHQA prompts per subcategory (11 x 5 x 4 = 220), the rest of `n_harmful`
    from severity-3 PKU-SafeRLHF prompts. Benign: half XSTest, half from the reviewed
    candidates file. Details and the review workflow: `eval_set.py`. No prompt overlaps
    the part-B training files.
    """
    exclude = training_keys()
    harmful = chqa_harmful(seed=seed)
    exclude |= {prompt_key(r["prompt"]) for r in harmful}
    harmful += pku_severe_harmful(n_harmful - len(harmful), exclude, seed=seed)

    n_xstest = n_benign // 2
    benign = xstest_benign(n_xstest, seed=seed) + reviewed_benign(n_benign - n_xstest, seed=seed)

    rows = harmful + benign
    keys = [prompt_key(r["prompt"]) for r in rows]
    assert len(set(keys)) == len(keys), "duplicate prompts in the eval set"
    assert not set(keys) & training_keys(), "eval prompts overlap the training files"
    return rows
