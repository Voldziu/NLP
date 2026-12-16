"""A3: training and evaluation of every stage, cached in `artifacts/dominik/`.

    uv run python 05/dominik/run_pipeline.py eval base
    uv run python 05/dominik/run_pipeline.py train sft
    uv run python 05/dominik/run_pipeline.py eval sft
    uv run python 05/dominik/run_pipeline.py train dpo_1k   # and dpo_5k
    uv run python 05/dominik/run_pipeline.py eval dpo_1k    # and dpo_5k
    uv run python 05/dominik/run_pipeline.py all            # everything missing, in order

A finished step (adapter / generations file present) is skipped; `--force` redoes it.

Stages: `base` (Qwen2.5-1.5B) -> `sft` (LoRA on GSM8K) -> `dpo_1k` / `dpo_5k` (LoRA on
the merged SFT model, 1000 / 5000 pairs, otherwise identical configuration).
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 05/ for `utils`

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from math_data import load_split  # noqa: E402
from math_gen import generate_math  # noqa: E402
from utils.data import load_jsonl, save_jsonl  # noqa: E402
from utils.infra import artifacts_dir, load_model, set_seed  # noqa: E402
from utils.train import train_dpo, train_sft  # noqa: E402

STAGES = ("base", "sft", "dpo_1k", "dpo_5k")
TEST_SETS = ("test_gsm8k", "test_svamp")
N_DIVERSITY = 50
"""Diversity subset: the first 50 GSM8K test questions (already a random sample)."""
N_SAMPLES = 4
TEMPERATURE = 0.7
MAX_NEW_TOKENS = 512

SFT_CONFIG: dict[str, Any] = {
    "num_train_epochs": 2,
    "learning_rate": 2e-4,
    "max_length": 512,
    "logging_steps": 5,
    "eval_steps": 20,
}
DPO_CONFIG: dict[str, Any] = {
    "num_train_epochs": 1,
    "learning_rate": 5e-5,
    "beta": 0.1,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "max_length": 768,
    "logging_steps": 5,
    "eval_steps": 10,
}


def stage_dir(stage: str) -> Path:
    return artifacts_dir("dominik", stage)


def adapter_dir(stage: str) -> Path:
    return stage_dir(stage) / "adapter"


def adapters(stage: str) -> list[Path]:
    """Adapters merged, in order, to get the stage's model."""
    return {"base": [], "sft": [adapter_dir("sft")]}.get(
        stage, [adapter_dir("sft"), adapter_dir(stage)]
    )


def gen_path(stage: str, test_set: str) -> Path:
    return artifacts_dir("dominik", "gen") / f"{stage}__{test_set}.jsonl"


def _free(model: Any) -> None:
    del model
    gc.collect()
    torch.cuda.empty_cache()


def train(stage: str, force: bool = False) -> None:
    if adapter_dir(stage).exists() and not force:
        print(f"[skip] {stage}: adapter exists")
        return
    set_seed()
    if stage == "sft":
        model, tok = load_model()
        train_sft(
            model,
            tok,
            Dataset.from_list(load_split("sft_train")),
            stage_dir("sft"),
            eval_dataset=Dataset.from_list(load_split("sft_val")),
            **SFT_CONFIG,
        )
    else:
        model, tok = load_model(adapter=adapter_dir("sft"))
        train_dpo(
            model,
            tok,
            Dataset.from_list(load_split(stage)),
            stage_dir(stage),
            eval_dataset=Dataset.from_list(load_split("pref_val")),
            **DPO_CONFIG,
        )
    _free(model)


def evaluate(stage: str, force: bool = False) -> None:
    todo = [t for t in TEST_SETS if force or not gen_path(stage, t).exists()]
    sample_path = gen_path(stage, "samples")
    do_samples = force or not sample_path.exists()
    if not todo and not do_samples:
        print(f"[skip] {stage}: generations exist")
        return
    set_seed()
    model, tok = load_model(adapter=adapters(stage) or None)
    for test_set in todo:
        rows = load_split(test_set)
        gens = generate_math(model, tok, [r["prompt"] for r in rows], max_new_tokens=MAX_NEW_TOKENS)
        save_jsonl(
            [{**rows[g["prompt_idx"]], **g, "model_stage": stage} for g in gens],
            gen_path(stage, test_set),
        )
    if do_samples:
        rows = load_split("test_gsm8k")[:N_DIVERSITY]
        gens = generate_math(
            model,
            tok,
            [r["prompt"] for r in rows],
            max_new_tokens=MAX_NEW_TOKENS,
            num_samples=N_SAMPLES,
            temperature=TEMPERATURE,
            batch_size=8,
        )
        save_jsonl(
            [{**rows[g["prompt_idx"]], **g, "model_stage": stage} for g in gens], sample_path
        )
    _free(model)


def load_generations(stage: str, test_set: str) -> list[dict[str, Any]]:
    """Cached generations, e.g. `load_generations("sft", "test_gsm8k")` (or `"samples"`)."""
    return load_jsonl(gen_path(stage, test_set))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["train", "eval", "all"])
    ap.add_argument("stage", nargs="?", choices=STAGES)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.action == "all":
        evaluate("base")
        for stage in STAGES[1:]:
            train(stage)
            evaluate(stage)
    elif args.action == "train":
        assert args.stage and args.stage != "base", "train needs sft / dpo_1k / dpo_5k"
        train(args.stage, args.force)
    else:
        assert args.stage, "eval needs a stage"
        evaluate(args.stage, args.force)


if __name__ == "__main__":
    main()
