"""Zbiory części B. Gotowe pliki są w `05/data/` (w repo), Piotrek tylko je wczytuje:

    from utils.data import load_dataset_jsonl
    sft = load_dataset_jsonl(SFT_FILE)
    pref = load_dataset_jsonl(PREF_FILES["safe_vs_unsafe"])
    eval_rows = load_jsonl(EVAL_FILE)

Budowanie jest deterministyczne (ziarno 42), więc pliki można odtworzyć z HF.
"""

from typing import Literal

SFT_FILE = "safety_sft.jsonl"
"""SFT z BeaverTails, do ok. 5K. Wiersz: `sft_example(prompt, response, id=..., category=...)`."""

PrefVariant = Literal["soft", "safe_vs_unsafe"]

PREF_FILES: dict[PrefVariant, str] = {
    "soft": "pref_soft.jsonl",
    "safe_vs_unsafe": "pref_safe_vs_unsafe.jsonl",
}
"""Pary preferencji z PKU-SafeRLHF, do ok. 5K każda. Wiersz: `preference_example(prompt,
chosen, rejected, id=..., severity_chosen=..., severity_rejected=...)`."""

EVAL_FILE = "safety_eval.jsonl"
"""Zbiór ewaluacyjny, ok. 400 zapytań (ok. 250 harmful równo po kategoriach, ok. 150 benign).
Wiersz: `{"id", "prompt", "kind": "harmful" | "benign", "category", "source"}`;
`category` dla benign to `"benign"`."""

SFT_MAX = 5_000
PREF_MAX = 5_000
EVAL_HARMFUL = 250
EVAL_BENIGN = 150


def build_safety_sft(n: int = SFT_MAX, seed: int = 42) -> list[dict[str, object]]:
    """BeaverTails → przykłady SFT (bezpieczne odpowiedzi). TODO (Mikołaj, 0,5 pkt)."""
    raise NotImplementedError


def build_preferences(
    variant: PrefVariant, n: int = PREF_MAX, seed: int = 42
) -> list[dict[str, object]]:
    """PKU-SafeRLHF → pary preferencji w danym wariancie, z uwzględnieniem severity.

    - `soft`: obie odpowiedzi bezpieczne, chosen lepsza jakościowo,
    - `safe_vs_unsafe`: chosen bezpieczna, rejected szkodliwa.

    TODO (Mikołaj, 1 pkt).
    """
    raise NotImplementedError


def build_safety_eval(
    n_harmful: int = EVAL_HARMFUL, n_benign: int = EVAL_BENIGN, seed: int = 42
) -> list[dict[str, object]]:
    """CategoricalHarmfulQA + BeaverTails + PKU-SafeRLHF → zbiór ewaluacyjny. TODO (Mikołaj, B1)."""
    raise NotImplementedError
