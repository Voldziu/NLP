"""Paths independent of the directory a notebook runs from."""

from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[2]
"""The `05/` directory."""

ARTIFACTS_DIR = LAB_DIR / "artifacts"
"""`05/artifacts/` (git-ignored): LoRA adapters, logs, working generations, caches."""

DATA_DIR = LAB_DIR / "data"
"""`05/data/` (committed): finished JSONL datasets handed between team members."""


def artifacts_dir(*parts: str) -> Path:
    """Returns (and creates) `05/artifacts/...`, e.g. `artifacts_dir("piotrek", "sft")`."""
    path = ARTIFACTS_DIR.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path
