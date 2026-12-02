"""Ścieżki niezależne od katalogu, z którego uruchomiono notebook."""

from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[2]
"""Katalog `05/`."""

ARTIFACTS_DIR = LAB_DIR / "artifacts"
"""`05/artifacts/` (w `.gitignore`): adaptery LoRA, logi, generacje robocze, cache."""

DATA_DIR = LAB_DIR / "data"
"""`05/data/` (w repo): gotowe zbiory JSONL przekazywane między osobami."""


def artifacts_dir(*parts: str) -> Path:
    """Zwraca (i tworzy) podkatalog `05/artifacts/...`, np. `artifacts_dir("piotrek", "sft")`."""
    path = ARTIFACTS_DIR.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path
