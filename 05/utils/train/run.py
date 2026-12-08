"""What SFT and DPO share: column selection, the train → save → log sequence, `TrainRun`."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from datasets import Dataset
from transformers import Trainer

from .logs import save_log_history


@dataclass
class TrainRun:
    """Training result: the adapter directory and the log history (loss, lr, DPO rewards...)."""

    adapter_dir: Path
    log_history: pd.DataFrame


def only_columns(ds: Dataset | None, columns: list[str]) -> Dataset | None:
    """Keeps the columns TRL needs; extra fields (`id`, `category`, ...) would get in the way."""
    return None if ds is None else ds.select_columns(columns)


def fit(trainer: Trainer, out_dir: Path) -> TrainRun:
    """Trains, saves the adapter to `out_dir/adapter` and the logs to `out_dir/log_history.csv`."""
    trainer.train()
    adapter_dir = out_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    return TrainRun(adapter_dir, save_log_history(trainer, out_dir))
