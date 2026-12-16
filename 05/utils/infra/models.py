"""Loading Qwen2.5 (the base model, optionally with LoRA adapters).

SFT, DPO and generation all use the conversational (`messages`) format, rendered by the
plain-text chat template that `load_tokenizer` installs (`chat_template.py`).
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

from .chat_template import PLAIN_CHAT_TEMPLATE
from .device import get_device

BASE_MODEL = "Qwen/Qwen2.5-1.5B"
"""Base model of both parts (not the Instruct variant). ~3 GB in bf16, ~6 GB in float32."""


def default_dtype(device: torch.device) -> torch.dtype:
    """bf16 on CUDA when supported, float32 otherwise (safer on MPS)."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def load_tokenizer(name: str = BASE_MODEL) -> PreTrainedTokenizerBase:
    """Tokenizer with the plain-text chat template, a `pad_token` and left padding.

    The template replaces Qwen's `<|im_start|>`/`<|im_end|>` one, whose tokens the base
    model never learned (see `chat_template.py`). Left padding is required by batched
    generation.
    """
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.chat_template = PLAIN_CHAT_TEMPLATE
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
    """Model + tokenizer, optionally with LoRA adapters, in eval mode on `device`.

    - `load_model()`: the base model.
    - `load_model(adapter=sft_dir)`: the SFT model. With `merge=True` the adapter is merged
      into the weights, so the result is a plain model: DPO starts from it (its reference
      is then the SFT model) and generation uses it.
    - `load_model(adapter=[sft_dir, dpo_dir])`: the DPO model (adapters merged in order).
    - `merge=False` keeps a `PeftModel` (one adapter only).
    """
    device = get_device() if device is None else torch.device(device)
    dtype = default_dtype(device) if dtype is None else dtype
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    adapters = [adapter] if isinstance(adapter, str | Path) else list(adapter or [])
    if not merge and len(adapters) > 1:
        raise ValueError("merge=False works with a single adapter only")
    for path in adapters:
        model = PeftModel.from_pretrained(model, str(path))
        if merge:
            model = model.merge_and_unload()
    model.to(device)
    model.eval()
    return model, load_tokenizer(name)
