"""Shared code for lab 5.

- `utils.infra`: device, seed, paths, loading Qwen2.5 (with or without LoRA adapters).
- `utils.data`: JSONL (`05/data/`) and TRL example formats (SFT, preference pairs).
- `utils.train`: SFT and DPO with LoRA adapters (TRL), logs and learning curves.
- `utils.generate`: greedy batched generation with the chat template.
- `utils.llm`: CLARIN chat clients and typed (structured) answers with a cache.
- `utils.judge`: judges (CLARIN LLMs and Llama Guard 2 via MLX on a Mac).
- `utils.safety`: part-B datasets and the safety evaluation (owner: Mikołaj).
"""
