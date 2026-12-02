"""JSONL read/write. Datasets handed between team members live in `05/data/` (committed)."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from datasets import Dataset

from ..infra.paths import DATA_DIR


def _resolve(path: str | Path) -> Path:
    """A bare file name (`"pref_soft.jsonl"`) means a file in `05/data/`."""
    path = Path(path)
    return path if path.is_absolute() or path.parent != Path(".") else DATA_DIR / path


def save_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> Path:
    """Writes rows, one JSON object per line (UTF-8, non-ASCII kept unescaped)."""
    path = _resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Reads JSONL as a list of dicts."""
    with _resolve(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_dataset_jsonl(path: str | Path) -> Dataset:
    """Reads JSONL as a `datasets.Dataset` (ready for `train_sft` / `train_dpo`)."""
    return Dataset.from_list(load_jsonl(path))
