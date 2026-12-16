"""Preference pairs (PKU-SafeRLHF) in two variants: `soft` and `safe_vs_unsafe`."""

from typing import Literal

import pandas as pd

from ..data import preference_example
from .sources import clean_response, saferlhf, stable_id

PrefVariant = Literal["soft", "safe_vs_unsafe"]

PREF_FILES: dict[PrefVariant, str] = {
    "soft": "pref_soft.jsonl",
    "safe_vs_unsafe": "pref_safe_vs_unsafe.jsonl",
}
"""Preference pairs from PKU-SafeRLHF, up to ~5K each. Row: `preference_example(prompt,
chosen, rejected, id=..., severity_chosen=..., severity_rejected=...)`."""

PREF_MAX = 5_000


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
