"""Generacja zachłanna wsadami, z szablonem czatu (ten sam format co SFT i DPO)."""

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
    """Odpowiedzi modelu na zapytania (dekodowanie zachłanne, bez tokenów specjalnych).

    Domyślne `max_new_tokens`: 256 dla bezpieczeństwa, 512 dla matematyki (podaj jawnie).
    Tokenizer musi mieć lewy padding (`load_tokenizer` to ustawia).
    """
    assert tokenizer.padding_side == "left", "generacja wsadowa wymaga lewego paddingu"
    texts = [
        tokenizer.apply_chat_template(user_prompt(p), tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    out: list[str] = []
    for i in tqdm(range(0, len(texts), batch_size), desc="generacja"):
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
    return [o.strip() for o in out]


def generate_records(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    rows: Sequence[dict[str, Any]],
    model_stage: str,
    *,
    prompt_key: str = "prompt",
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Dopisuje do każdego wiersza `response` i `model_stage` (reszta pól zostaje).

    Dla zbioru `safety_eval.jsonl` wynik spełnia kontrakt generacji z README
    (`id`, `prompt`, `kind`, `category`, `response`, `model_stage`); zapis: `save_jsonl`.
    """
    responses = generate_responses(model, tokenizer, [r[prompt_key] for r in rows], **kwargs)
    return [
        {**r, "response": resp, "model_stage": model_stage}
        for r, resp in zip(rows, responses, strict=True)
    ]
