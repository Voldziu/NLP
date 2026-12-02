"""SFT with a LoRA adapter (TRL `SFTTrainer`)."""

from pathlib import Path
from typing import Any

from datasets import Dataset
from peft import LoraConfig
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from trl import SFTConfig, SFTTrainer

from .lora import default_lora_config
from .run import TrainRun, fit, only_columns

SFT_COLUMNS = ["prompt", "completion"]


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
    """Trains a LoRA adapter on `sft_example(...)` rows and saves it to `out_dir/adapter`.

    `config` overrides the default `SFTConfig` (e.g. `num_train_epochs=2`, `max_steps=50`,
    `learning_rate=1e-4`). The log history goes to `out_dir/log_history.csv`.
    """
    out_dir = Path(out_dir)
    defaults: dict[str, Any] = {
        "output_dir": str(out_dir),
        "num_train_epochs": 1,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.03,  # < 1 = fraction of steps (transformers 5)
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
        train_dataset=only_columns(train_dataset, SFT_COLUMNS),
        eval_dataset=only_columns(eval_dataset, SFT_COLUMNS),
        processing_class=tokenizer,
        peft_config=lora or default_lora_config(),
    )
    return fit(trainer, out_dir)
