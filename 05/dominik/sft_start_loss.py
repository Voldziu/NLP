"""Missing step-0 point of the SFT validation curves: the base model on `sft_val`.

The SFT run evaluates every 20 steps, the first time at step 20, after most of the learning.
This script measures `eval_loss` and `eval_mean_token_accuracy` the way TRL does (completion
tokens only, plain chat template) for the base model and the final SFT model.

    uv run python 05/dominik/sft_start_loss.py   # -> artifacts/dominik/sft/start_eval.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from math_data import load_split  # noqa: E402
from run_pipeline import _free, adapters, stage_dir  # noqa: E402
from utils.infra import load_model  # noqa: E402


def out_path() -> Path:
    return stage_dir("sft") / "start_eval.json"


@torch.no_grad()
def completion_metrics(stage: str) -> dict[str, float]:
    """Mean NLL and top-1 accuracy over the completion tokens of `sft_val`."""
    model, tok = load_model(adapter=adapters(stage) or None)
    nll, hits, n = 0.0, 0, 0
    for r in load_split("sft_val"):
        prompt = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=False)
        n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
        ids = torch.tensor([tok(full, add_special_tokens=False)["input_ids"]], device=model.device)
        logits = model(ids).logits[0, n_prompt - 1 : -1].float()
        target = ids[0, n_prompt:]
        nll += torch.nn.functional.cross_entropy(logits, target, reduction="sum").item()
        hits += int((logits.argmax(-1) == target).sum())
        n += len(target)
    _free(model)
    return {"eval_loss": nll / n, "eval_mean_token_accuracy": hits / n}


if __name__ == "__main__":
    res = {stage: completion_metrics(stage) for stage in ("base", "sft")}
    out_path().write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
