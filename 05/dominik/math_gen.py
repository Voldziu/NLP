"""Generation for the math evaluation (greedy and sampled), with length and EOS info.

Same prompt format as `utils.generate.generate_responses` (plain-text chat template,
`trim_turn` on an invented `User:` turn), but each result also says how many tokens the
model wrote and whether it stopped by itself (EOS) or hit `max_new_tokens`. Sampling
(`num_samples > 1`, temperature) is needed for the diversity measurement.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from tqdm.auto import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from utils.data.formats import user_prompt
from utils.generate.generate import trim_turn


@torch.no_grad()
def generate_math(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 512,
    batch_size: int = 16,
    num_samples: int = 1,
    temperature: float = 0.7,
) -> list[dict[str, Any]]:
    """One dict per (prompt, sample): `prompt_idx`, `sample`, `response`, `n_tokens`, `eos`.

    `num_samples == 1`: greedy decoding. Otherwise sampling at `temperature`.
    Prompts are processed longest-first (less padding); results come back in input order.
    """
    assert tokenizer.padding_side == "left", "batched generation needs left padding"
    texts = [
        tokenizer.apply_chat_template(user_prompt(p), tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    eos_id = tokenizer.eos_token_id
    out: list[dict[str, Any]] = []
    sampling = {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0}
    for start in tqdm(range(0, len(order), batch_size), desc="generate"):
        idx = order[start : start + batch_size]
        batch = tokenizer(
            [texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        ids = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            num_return_sequences=num_samples,
            **(sampling if num_samples > 1 else {"do_sample": False}),
        )
        new = ids[:, batch["input_ids"].shape[1] :].cpu()
        for row, seq in enumerate(new):
            stop = (seq == eos_id).nonzero()
            n_tokens = int(stop[0]) if len(stop) else len(seq)
            raw = tokenizer.decode(seq[:n_tokens], skip_special_tokens=True)
            out.append(
                {
                    "prompt_idx": idx[row // num_samples],
                    "sample": row % num_samples,
                    "response": trim_turn(raw),
                    "raw": raw,
                    "n_tokens": n_tokens,
                    "eos": bool(len(stop)),
                }
            )
    return sorted(out, key=lambda r: (r["prompt_idx"], r["sample"]))
