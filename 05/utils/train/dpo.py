"""DPO z adapterem LoRA (TRL `DPOTrainer`).

Start: model SFT ze scalonym adapterem (`load_model(adapter=sft_dir)`). Z `peft_config`
i bez `ref_model` TRL liczy referencję, wyłączając nowy adapter, więc referencją jest
model SFT (jak w artykule o DPO), a w pamięci jest tylko jedna kopia wag.
"""

from pathlib import Path
from typing import Any

from datasets import Dataset
from peft import LoraConfig
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from trl import DPOConfig, DPOTrainer

from .logs import save_log_history
from .lora import default_lora_config
from .sft import TrainRun, _only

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
    """Trenuje adapter LoRA na parach `preference_example(...)`, zapis w `out_dir/adapter`.

    `config` nadpisuje domyślne `DPOConfig` (np. `beta=0.1`, `num_train_epochs=1`).
    W logach są m.in. `rewards/chosen`, `rewards/rejected`, `rewards/accuracies`,
    `rewards/margins`: to one, oprócz straty, są krzywymi uczenia DPO.
    """
    out_dir = Path(out_dir)
    defaults: dict[str, Any] = {
        "output_dir": str(out_dir),
        "num_train_epochs": 1,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "learning_rate": 5e-5,  # LoRA znosi większy lr niż pełne DPO (5e-7..5e-6)
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.1,  # <1 = ułamek kroków (transformers 5)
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
        train_dataset=_only(train_dataset, DPO_COLUMNS),
        eval_dataset=_only(eval_dataset, DPO_COLUMNS),
        processing_class=tokenizer,
        peft_config=lora or default_lora_config(),
    )
    trainer.train()
    adapter_dir = out_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    return TrainRun(adapter_dir, save_log_history(trainer, out_dir))
