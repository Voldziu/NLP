"""Wspólny kod do zadania 5.

- `utils.infra`: urządzenie, ziarno, ścieżki, ładowanie Qwen2.5 (z adapterem LoRA lub bez).
- `utils.data`: JSONL (`05/data/`) i formaty przykładów dla TRL (SFT, pary preferencji).
- `utils.train`: SFT i DPO z adapterami LoRA (TRL), logi i krzywe uczenia.
- `utils.generate`: generacja zachłanna wsadami (szablon czatu) i zapis generacji.
- `utils.judge`: sędziowie z CLARIN i Llama Guard 2 (MLX, lokalnie na Macu).
- `utils.safety`: dane B i framework oceny bezpieczeństwa (Mikołaj); Piotrek importuje.
"""
