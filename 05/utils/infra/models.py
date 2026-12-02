"""Ładowanie Qwen2.5 (model bazowy, opcjonalnie z adapterem LoRA).

Modele bazowe Qwen2.5 mają w tokenizerze szablon czatu (ten sam co wersje Instruct),
więc SFT, DPO i generacja używają formatu konwersacyjnego (`messages`).
"""

from collections.abc import Sequence
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .device import get_device

BASE_MODEL = "Qwen/Qwen2.5-1.5B"
"""Model bazowy w obu częściach (nie wariant Instruct). ok. 3 GB w bf16, 6 GB w float32."""


def default_dtype(device: torch.device) -> torch.dtype:
    """bf16 na CUDA (jeśli wspierane), w pozostałych przypadkach float32 (bezpieczniej na MPS)."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def load_tokenizer(name: str = BASE_MODEL) -> PreTrainedTokenizerBase:
    """Tokenizer z `pad_token` i lewym paddingiem (wymagany przy generacji wsadowej)."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(
    name: str = BASE_MODEL,
    adapter: str | Path | Sequence[str | Path] | None = None,
    *,
    merge: bool = True,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Model + tokenizer, opcjonalnie z adapterem LoRA.

    - `load_model()`: model bazowy.
    - `load_model(adapter=sft_dir)`: model SFT. Przy `merge=True` adapter jest scalany
      z wagami, więc wynik jest zwykłym modelem: tak startujemy DPO (referencją DPO jest
      wtedy model SFT) i tak generujemy.
    - `load_model(adapter=[sft_dir, dpo_dir])`: model DPO (adaptery scalane po kolei).
    - `merge=False` zostawia `PeftModel` (tylko z jednym adapterem).

    Do treningu nie przenosimy modelu na urządzenie ręcznie: robi to `Trainer`.
    """
    device = get_device() if device is None else torch.device(device)
    dtype = default_dtype(device) if dtype is None else dtype
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    adapters = [adapter] if isinstance(adapter, str | Path) else list(adapter or [])
    if not merge and len(adapters) > 1:
        raise ValueError("merge=False działa tylko z jednym adapterem")
    for path in adapters:
        model = PeftModel.from_pretrained(model, str(path))
        if merge:
            model = model.merge_and_unload()
    model.to(device)
    model.eval()
    return model, load_tokenizer(name)
