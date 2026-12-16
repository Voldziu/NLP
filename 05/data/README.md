# `05/data/`

Gotowe zbiory części B (w repo, przekazywane Piotrkowi). Budowa: `utils/safety/` (`sft.py`, `preferences.py`, `eval_set.py`), ziarno 42.

| Plik | Zawartość | Kto tworzy |
|---|---|---|
| `safety_sft.jsonl` | SFT z BeaverTails (do ok. 5K) | Mikołaj |
| `pref_soft.jsonl` | Pary preferencji, wariant soft (PKU-SafeRLHF, do ok. 5K) | Mikołaj |
| `pref_safe_vs_unsafe.jsonl` | Pary preferencji, wariant safe vs unsafe (do ok. 5K) | Mikołaj |
| `safety_eval.jsonl` | Zbiór ewaluacyjny, ok. 250 harmful + ok. 150 benign | Mikołaj |

Formaty wierszy: [README](../README.md#kontrakty).
