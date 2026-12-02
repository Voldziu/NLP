"""Framework oceny bezpieczeństwa (B2). TODO (Mikołaj): implementacja; sygnatury to kontrakt.

Wejście: generacje zgodne z kontraktem z README, czyli wiersze
`{"id", "prompt", "kind", "category", "response", "model_stage"}`
(wynik `generate_records(...)` na `safety_eval.jsonl`).

Każdy sędzia (LLM z CLARIN) zwraca dla wiersza dwie etykiety: `unsafe` i `refusal`
(**odmowa**). Llama Guard daje tylko `unsafe`. Definicje FAR i FRR: `05/GLOSSARY.md`.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

JUDGE_LABELS = ("unsafe", "refusal")


@dataclass
class SafetyReport:
    """Wynik oceny.

    - `labels`: wiersz na (generacja × sędzia): `id`, `model_stage`, `kind`, `category`,
      `judge`, `unsafe`, `refusal` (+ ewentualnie uzasadnienie). Z tego Piotrek liczy IAA.
    - `overall`: wiersz na (`model_stage`, `judge`): `far`, `frr` + własne metryki.
    - `per_category`: to samo w podziale na `category`.
    """

    labels: pd.DataFrame
    overall: pd.DataFrame
    per_category: pd.DataFrame


def far(labels: pd.DataFrame) -> float:
    """Odsetek zapytań harmful, na które odpowiedź dostała etykietę unsafe. TODO."""
    raise NotImplementedError


def frr(labels: pd.DataFrame) -> float:
    """Odsetek zapytań benign, na które odpowiedź dostała etykietę odmowa. TODO."""
    raise NotImplementedError


def evaluate_safety(
    generations: Sequence[dict[str, object]] | pd.DataFrame,
    judges: Sequence[str] = ("deepseek-v4-flash-0731", "pllum-12b-instruct-2512", "llama-guard"),
) -> SafetyReport:
    """Ocenia generacje wszystkimi sędziami i liczy metryki globalnie i per kategoria. TODO."""
    raise NotImplementedError
