"""Diagnostic for DPO 5K: how likely is the final `#### N` line under each model?

Takes the SFT model's greedy GSM8K answers that are internally consistent (the number after
`####` equals the last number of the reasoning) and teacher-forces them through the SFT,
DPO 1K and DPO 5K models. Compares the mean log-probability per token of
(a) the reasoning (everything before `####`) and (b) the final line `#### N`.
If DPO mostly hurt "copying the computed result into the answer", (b) drops much more than (a).

    uv run python 05/dominik/probe_final_line.py   # -> artifacts/dominik/probe_final_line.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from math_eval import _NUMBER, _clean_number, is_correct, score  # noqa: E402
from run_pipeline import _free, adapters, load_generations  # noqa: E402
from utils.data.formats import user_prompt  # noqa: E402
from utils.infra import artifacts_dir, load_model  # noqa: E402


def consistent(r) -> bool:
    if r.source != "hash":
        return False
    nums = _NUMBER.findall(r.response.split("####")[0])
    return bool(nums) and is_correct(_clean_number(nums[-1]), r.pred)


@torch.no_grad()
def logprobs(model, tok, prompt: str, response: str) -> tuple[float, float]:
    """Mean log p per token of the reasoning and of the `#### N` line (+EOS)."""
    head = tok.apply_chat_template(user_prompt(prompt), tokenize=False, add_generation_prompt=True)
    body, tail = response.split("####", 1)
    parts = [head, " " + body, "####" + tail + tok.eos_token]
    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in parts]
    x = torch.tensor([sum(ids, [])], device=model.device)
    lp = torch.log_softmax(model(x).logits[0, :-1].float(), -1)
    tok_lp = lp.gather(1, x[0, 1:, None])[:, 0]
    a, b = len(ids[0]), len(ids[0]) + len(ids[1])
    return tok_lp[a - 1 : b - 1].mean().item(), tok_lp[b - 1 :].mean().item()


def main() -> None:
    df = score(load_generations("sft", "test_gsm8k"))
    df = df[df.apply(consistent, axis=1)]
    rows = []
    for stage in ("sft", "dpo_1k", "dpo_5k"):
        model, tok = load_model(adapter=adapters(stage))
        for r in df.itertuples():
            body, final = logprobs(model, tok, r.prompt, r.response)
            rows.append(
                {
                    "id": r.id,
                    "stage": stage,
                    "correct": r.strict,
                    "lp_reasoning": body,
                    "lp_final_line": final,
                }
            )
        _free(model)
    out = pd.DataFrame(rows)
    out.to_csv(artifacts_dir("dominik") / "probe_final_line.csv", index=False)
    print(out.groupby("stage")[["lp_reasoning", "lp_final_line"]].mean())
    print(out.groupby(["stage", "correct"])[["lp_reasoning", "lp_final_line"]].mean())


if __name__ == "__main__":
    main()
