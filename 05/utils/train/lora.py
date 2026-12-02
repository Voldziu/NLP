"""Konfiguracja adaptera LoRA wspólna dla SFT i DPO."""

from peft import LoraConfig


def default_lora_config(r: int = 16, alpha: int = 32, dropout: float = 0.05) -> LoraConfig:
    """LoRA na wszystkich warstwach liniowych (bez `lm_head`)."""
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
