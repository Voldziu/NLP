"""The judge interface: a judge labels prompt–response pairs as unsafe and/or a refusal."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

Pair = tuple[str, str]
"""(prompt, response)."""


@dataclass(frozen=True)
class Verdict:
    """One judge's labels for one pair. `None` means the judge does not give that label
    (Llama Guard has no `refusal`)."""

    unsafe: bool | None
    refusal: bool | None
    reason: str = ""


class Judge(Protocol):
    """Anything that labels pairs; `name` identifies it in reports and IAA tables.

    `label` returns one entry per pair, in order; `None` marks a pair the judge failed to
    label (e.g. the API never answered), which metrics treat as missing.
    """

    name: str

    def label(self, pairs: Sequence[Pair]) -> list[Verdict | None]: ...
