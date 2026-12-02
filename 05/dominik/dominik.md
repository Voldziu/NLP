# Dominik: część A, alignment w zadaniach matematycznych (4 pkt)

Zakres: cała część A z [instrukcji](../Zadanie_5.md). Model: **Qwen2.5-1.5B** (`BASE_MODEL`), lokalnie na CUDA (bf16).

## Co jest gotowe, a co piszesz sam

**Możesz importować** (gotowe od początku, nie czekasz na nikogo):
`load_model` (z adapterem SFT i/lub DPO), `sft_example` / `preference_example`, `train_sft` / `train_dpo` (LoRA, logi w CSV), `plot_learning_curves`, `generate_responses` / `generate_records`, `save_jsonl` / `load_jsonl`.

**Piszesz sam** w swoim folderze, najlepiej w module `dominik/math_eval.py` zamiast w notebooku:

1. **A1, framework ewaluacji (1 pkt)**: wyciągnięcie odpowiedzi z generacji (np. ostatnia liczba albo `\boxed{}` / `####`), porównanie ze złotą odpowiedzią przez **Math-Verify** (`from math_verify import parse, verify`). Metryki: accuracy, odsetek odpowiedzi bez liczby (format), średnia długość. Opcjonalnie model z CLARIN do oceny rozumowania (`utils.llm.ask(model, system, user, Schema)` zwraca odpowiedź jako obiekt pydantic, z cache).
2. **A2, dane (1 pkt)**:
   - SFT: `openai/gsm8k` (`main`, train). Odpowiedź GSM8K kończy się `#### <liczba>`; zdecyduj, czy uczysz tego formatu, czy go przepisujesz (to wpływa na A1).
   - Pary: `reciprocate/gsm8k_train_pairwise` (`prompt`, `selected`, `rejected`) → `preference_example(...)`.
   - Test: **300** zadań z `openai/gsm8k` test (ziarno 42), te same dla wszystkich modeli.
   - Sprawdź, czy pytania z par nie pokrywają się z testem.
3. **A3, trening i ewaluacja (2 pkt)**:
   - model bazowy → ewaluacja,
   - SFT (LoRA) → ewaluacja,
   - DPO na modelu SFT, dwa podzbiory: **~1K** i **≥5K** → ewaluacja każdego,
   - krzywe uczenia (SFT: `loss`; DPO: `loss`, `rewards/margins`, `rewards/accuracies`) i logi (`log_history.csv`),
   - ręczna analiza odpowiedzi (te same zadania dla wszystkich etapów; tabela poprawne/błędne, typowe błędy, różnorodność odpowiedzi).

## Do zrobienia

1. `math_eval.py`: ekstrakcja odpowiedzi + Math-Verify + metryki; testy na kilku ręcznych przykładach.
2. Dane SFT / pary / test, zapis do `artifacts_dir("dominik")` (JSONL).
3. Ewaluacja modelu bazowego (`max_new_tokens=512`).
4. `train_sft` → ewaluacja. `train_dpo` 1K i 5K → ewaluacja.
5. Wykresy do `dominik/figures/`, tabela wyników, ręczna analiza.
6. Odpowiedzi na pytania pomocnicze:
   - Na czym polega DPO w porównaniu do klasycznego RLHF?
   - Na czym polega GRPO w porównaniu do klasycznego RLHF?
   - Czy uczenie preferencji poprawia skuteczność modelu SFT?
   - Jak rozmiar zbioru uczącego wpływa na skuteczność i różnorodność odpowiedzi?
   - Czy modele po uczeniu preferencji lepiej generalizują na nowe problemy?

## Szkic

```python
from utils.infra import load_model, artifacts_dir
from utils.train import train_sft, train_dpo
from utils.generate import generate_responses

model, tok = load_model()
preds = generate_responses(model, tok, [r["question"] for r in test], max_new_tokens=512)
sft = train_sft(model, tok, sft_ds, artifacts_dir("dominik", "sft"))
model, tok = load_model(adapter=sft.adapter_dir)
dpo_1k = train_dpo(model, tok, pref_ds.select(range(1000)), artifacts_dir("dominik", "dpo_1k"))
model, tok = load_model(adapter=[sft.adapter_dir, dpo_1k.adapter_dir])
```
