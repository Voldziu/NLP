"""SFT z adapterem LoRA (TRL `SFTTrainer`)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset
from peft import LoraConfig
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from trl import SFTConfig, SFTTrainer

from .logs import save_log_history
from .lora import default_lora_config

SFT_COLUMNS = ["prompt", "completion"]


@dataclass
class TrainRun:
    """Wynik treningu: katalog z adapterem i historia logów (strata, lr, nagrody DPO...)."""

    adapter_dir: Path
    log_history: pd.DataFrame


def _only(ds: Dataset | None, columns: list[str]) -> Dataset | None:
    """Zostawia kolumny, których potrzebuje TRL (`id`, `category` itp. by przeszkadzały)."""
    if ds is None:
        return None
    return ds.select_columns(columns)


def train_sft(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    train_dataset: Dataset,
    out_dir: str | Path,
    *,
    eval_dataset: Dataset | None = None,
    lora: LoraConfig | None = None,
    **config: Any,
) -> TrainRun:
    """Trenuje adapter LoRA na przykładach `sft_example(...)` i zapisuje go w `out_dir/adapter`.

    `config` nadpisuje domyślne `SFTConfig` (np. `num_train_epochs=2`, `max_steps=50`,
    `learning_rate=1e-4`). Historia logów trafia do `out_dir/log_history.csv`.
    """
    out_dir = Path(out_dir)
    defaults: dict[str, Any] = {
        "output_dir": str(out_dir),
        "num_train_epochs": 1,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.03,  # <1 = ułamek kroków (transformers 5)
        "max_length": 1024,
        "logging_steps": 10,
        "eval_strategy": "steps" if eval_dataset is not None else "no",
        "eval_steps": 50,
        "save_strategy": "no",
        "report_to": "none",
        "seed": 42,
    }
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**(defaults | config)),
        train_dataset=_only(train_dataset, SFT_COLUMNS),
        eval_dataset=_only(eval_dataset, SFT_COLUMNS),
        processing_class=tokenizer,
        peft_config=lora or default_lora_config(),
    )
    trainer.train()
    adapter_dir = out_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    return TrainRun(adapter_dir, save_log_history(trainer, out_dir))
