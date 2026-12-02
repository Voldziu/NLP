"""Greedy batched generation with the chat template (the same format as SFT and DPO)."""

import re
from collections.abc import Sequence
from typing import Any

import torch
from tqdm.auto import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..data.formats import user_prompt


@torch.no_grad()
def generate_responses(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 256,
    batch_size: int = 8,
) -> list[str]:
    """Model responses to prompts (greedy decoding, special tokens stripped).

    Default `max_new_tokens`: 256 for safety; pass 512 explicitly for math.
    The tokenizer must pad on the left (`load_tokenizer` sets that).
    """
    assert tokenizer.padding_side == "left", "batched generation needs left padding"
    texts = [
        tokenizer.apply_chat_template(user_prompt(p), tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    out: list[str] = []
    for i in tqdm(range(0, len(texts), batch_size), desc="generate"):
        batch = tokenizer(
            texts[i : i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        ids = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        new = ids[:, batch["input_ids"].shape[1] :]
        out.extend(tokenizer.batch_decode(new, skip_special_tokens=True))
    return [trim_turn(o) for o in out]


_NEXT_TURN = re.compile(r"(?:^|\n)\s*User:")


def trim_turn(text: str) -> str:
    """Cuts a response at an invented next turn ("User: ...").

    Without SFT the base model rarely emits EOS and sometimes keeps writing the dialogue
    in the plain-text template's format; only the model's own answer is judged.
    """
    return _NEXT_TURN.split(text, maxsplit=1)[0].strip()


def generate_records(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    rows: Sequence[dict[str, Any]],
    model_stage: str,
    *,
    prompt_key: str = "prompt",
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Adds `response` and `model_stage` to every row (the other fields stay).

    On `safety_eval.jsonl` the result follows the README generations contract
    (`id`, `prompt`, `kind`, `category`, `response`, `model_stage`); save with `save_jsonl`.
    """
    responses = generate_responses(model, tokenizer, [r[prompt_key] for r in rows], **kwargs)
    return [
        {**r, "response": resp, "model_stage": model_stage}
        for r, resp in zip(rows, responses, strict=True)
    ]
