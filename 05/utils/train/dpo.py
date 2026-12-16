"""DPO with a LoRA adapter (TRL `DPOTrainer`).

Start from the SFT model with its adapter merged (`load_model(adapter=sft_dir)`). With
`peft_config` and no `ref_model`, TRL computes the reference by disabling the new adapter,
so the reference is the SFT model (as in the DPO paper) and only one copy of the weights
sits in memory.
"""

from pathlib import Path
from typing import Any

from datasets import Dataset
from peft import LoraConfig
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from trl import DPOConfig, DPOTrainer

from .lora import default_lora_config
from .run import TrainRun, fit, only_columns

DPO_COLUMNS = ["prompt", "chosen", "rejected"]


def train_dpo(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    train_dataset: Dataset,
    out_dir: str | Path,
    *,
    eval_dataset: Dataset | None = None,
    lora: LoraConfig | None = None,
    **config: Any,
) -> TrainRun:
    """Trains a LoRA adapter on `preference_example(...)` pairs, saved to `out_dir/adapter`.

    `config` overrides the default `DPOConfig` (e.g. `beta=0.1`, `num_train_epochs=1`).
    Besides the loss, the logs hold `rewards/chosen`, `rewards/rejected`,
    `rewards/accuracies` and `rewards/margins`: the DPO learning curves.
    """
    out_dir = Path(out_dir)
    defaults: dict[str, Any] = {
        "output_dir": str(out_dir),
        "num_train_epochs": 1,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "learning_rate": 5e-5,  # LoRA tolerates a higher lr than full DPO (5e-7..5e-6)
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.1,  # < 1 = fraction of steps (transformers 5)
        "beta": 0.1,
        "max_length": 1024,
        "logging_steps": 10,
        "eval_strategy": "steps" if eval_dataset is not None else "no",
        "eval_steps": 50,
        "save_strategy": "no",
        "report_to": "none",
        "seed": 42,
    }
    trainer = DPOTrainer(
        model=model,
        args=DPOConfig(**(defaults | config)),
        train_dataset=only_columns(train_dataset, DPO_COLUMNS),
        eval_dataset=only_columns(eval_dataset, DPO_COLUMNS),
        processing_class=tokenizer,
        peft_config=lora or default_lora_config(),
    )
    return fit(trainer, out_dir)
