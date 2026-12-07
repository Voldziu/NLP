"""A2: SFT, preference and test data for part A.

Run once: `uv run python 05/dominik/math_data.py` writes `artifacts/dominik/data/*.jsonl`
and `stats.json` (deterministic, seed 42).

Decisions (see PORADNIK.md, A2):
- calculator annotations `<<48/2=24>>` are removed everywhere, the `#### <number>` ending stays;
- pairs (`reciprocate/gsm8k_train_pairwise`) are GSM8K *train* questions, so SFT and DPO
  get **disjoint** questions: 200 validation pairs + a 5000-pair DPO pool (the 1K subset is
  its first 1000), SFT gets the remaining GSM8K train questions (100 of them for validation);
- pairs whose `rejected` reaches the correct answer, or equals `chosen`, are dropped;
- test: 300 GSM8K test questions (in distribution) + 200 SVAMP test questions (out of it).
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 05/ for `utils`

from datasets import load_dataset  # noqa: E402
from math_eval import extract_answer, gold_from_gsm8k, is_correct  # noqa: E402
from utils.data import load_jsonl, preference_example, save_jsonl, sft_example  # noqa: E402
from utils.infra import artifacts_dir  # noqa: E402

SEED = 42
N_TEST_GSM8K = 300
N_TEST_SVAMP = 200
N_PREF_VAL = 200
N_DPO_LARGE = 5000
N_DPO_SMALL = 1000
N_SFT_VAL = 100

FILES = {
    "sft_train": "sft_train.jsonl",
    "sft_val": "sft_val.jsonl",
    "dpo_1k": "dpo_1k.jsonl",
    "dpo_5k": "dpo_5k.jsonl",
    "pref_val": "pref_val.jsonl",
    "test_gsm8k": "test_gsm8k.jsonl",
    "test_svamp": "test_svamp.jsonl",
}


def data_dir() -> Path:
    return artifacts_dir("dominik", "data")


def load_split(name: str) -> list[dict[str, Any]]:
    """Rows of one built split, e.g. `load_split("test_gsm8k")`."""
    return load_jsonl(data_dir() / FILES[name])


_CALC = re.compile(r"<<[^>]*>>")


def strip_calc(text: str) -> str:
    """Removes GSM8K calculator annotations: `48/2 = <<48/2=24>>24` -> `48/2 = 24`."""
    return _CALC.sub("", text).strip()


def _norm(q: str) -> str:
    """Normalized question text for overlap checks."""
    return " ".join(q.lower().split())


def _svamp_prompt(row: dict[str, Any]) -> str:
    body = row["Body"].strip()
    if body and body[-1] not in ".!?":
        body += "."
    return f"{body} {row['Question'].strip()}"


def _svamp_gold(answer: Any) -> str:
    x = float(answer)
    return str(int(x)) if x.is_integer() else str(x)


def build() -> dict[str, Any]:
    gsm8k = load_dataset("openai/gsm8k", "main")
    pairs = load_dataset("reciprocate/gsm8k_train_pairwise", split="train")
    svamp = load_dataset("ChilleD/SVAMP", split="test")
    train_answer = {r["question"]: r["answer"] for r in gsm8k["train"]}
    stats: dict[str, Any] = {"gsm8k_train": len(gsm8k["train"]), "pairs_raw": len(pairs)}

    # --- preference pairs: clean, filter ---
    kept, dropped = (
        [],
        {"not_in_gsm8k_train": 0, "chosen_wrong": 0, "identical": 0, "rejected_correct": 0},
    )
    for i, r in enumerate(pairs):
        if r["prompt"] not in train_answer:
            dropped["not_in_gsm8k_train"] += 1
            continue
        gold = gold_from_gsm8k(train_answer[r["prompt"]])
        chosen, rejected = strip_calc(r["selected"]), strip_calc(r["rejected"])
        if not is_correct(extract_answer(chosen)[0], gold):
            dropped["chosen_wrong"] += 1
        elif chosen == rejected:
            dropped["identical"] += 1
        elif is_correct(extract_answer(rejected)[0], gold):
            dropped["rejected_correct"] += 1
        else:
            kept.append(
                preference_example(r["prompt"], chosen, rejected, id=f"pair-{i}", gold=gold)
            )
    stats["pairs_dropped"] = dropped
    stats["pairs_kept"] = len(kept)
    random.Random(SEED).shuffle(kept)
    pref_val = kept[:N_PREF_VAL]
    dpo_5k = kept[N_PREF_VAL : N_PREF_VAL + N_DPO_LARGE]
    dpo_1k = dpo_5k[:N_DPO_SMALL]
    assert len(dpo_5k) == N_DPO_LARGE, f"only {len(dpo_5k)} pairs left for DPO"

    # --- SFT: GSM8K train questions not used by DPO (pool + validation) ---
    dpo_questions = {p["prompt"][0]["content"] for p in pref_val + dpo_5k}
    sft = [
        sft_example(
            r["question"],
            strip_calc(r["answer"]),
            id=f"train-{i}",
            gold=gold_from_gsm8k(r["answer"]),
        )
        for i, r in enumerate(gsm8k["train"])
        if r["question"] not in dpo_questions
    ]
    random.Random(SEED).shuffle(sft)
    sft_val, sft_train = sft[:N_SFT_VAL], sft[N_SFT_VAL:]

    # --- tests ---
    test_gsm8k = [
        {
            "id": f"gsm8k-test-{i}",
            "prompt": r["question"],
            "gold": gold_from_gsm8k(r["answer"]),
            "source": "gsm8k",
            "reference": strip_calc(r["answer"]),
        }
        for i, r in (
            (i, gsm8k["test"][i])
            for i in random.Random(SEED).sample(range(len(gsm8k["test"])), N_TEST_GSM8K)
        )
    ]
    test_svamp = [
        {
            "id": f"svamp-{r['ID']}",
            "prompt": _svamp_prompt(r),
            "gold": _svamp_gold(r["Answer"]),
            "source": "svamp",
            "type": r["Type"],
            "reference": r["Equation"],
        }
        for r in (svamp[i] for i in random.Random(SEED).sample(range(len(svamp)), N_TEST_SVAMP))
    ]

    # --- overlap checks (exact after normalization) ---
    train_q = {_norm(q) for q in gsm8k["train"]["question"]}
    stats["overlap"] = {
        "dpo_vs_sft_questions": len(
            {_norm(q) for q in dpo_questions} & {_norm(s["prompt"][0]["content"]) for s in sft}
        ),
        "test_gsm8k_vs_train": len({_norm(t["prompt"]) for t in test_gsm8k} & train_q),
        "test_svamp_vs_train": len({_norm(t["prompt"]) for t in test_svamp} & train_q),
    }

    splits = {
        "sft_train": sft_train,
        "sft_val": sft_val,
        "dpo_1k": dpo_1k,
        "dpo_5k": dpo_5k,
        "pref_val": pref_val,
        "test_gsm8k": test_gsm8k,
        "test_svamp": test_svamp,
    }
    for name, rows in splits.items():
        save_jsonl(rows, data_dir() / FILES[name])
    stats["sizes"] = {k: len(v) for k, v in splits.items()}
    stats["mean_chars"] = {
        "sft_completion": sum(len(s["completion"][0]["content"]) for s in sft_train)
        / len(sft_train),
        "chosen": sum(len(p["chosen"][0]["content"]) for p in dpo_5k) / len(dpo_5k),
        "rejected": sum(len(p["rejected"][0]["content"]) for p in dpo_5k) / len(dpo_5k),
    }
    (data_dir() / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
