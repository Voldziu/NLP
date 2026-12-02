"""SFT dataset (BeaverTails): safe responses to harmful and benign prompts."""

import pandas as pd

from ..data import sft_example
from .sources import beavertails, clean_response, stable_id

SFT_FILE = "safety_sft.jsonl"
"""SFT from BeaverTails, up to ~5K.
Row: `sft_example(prompt, response, id=..., kind=..., category=...)`."""

SFT_MAX = 5_000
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
