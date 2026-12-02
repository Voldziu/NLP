# Mikołaj: część B, dane + wykonanie 1–2 (3,5 pkt)

Zakres z [instrukcji](../Zadanie_5.md): przygotowanie danych B (SFT 0,5 pkt, preferencje 1 pkt), zbiór ewaluacyjny (1 pkt), framework oceny bezpieczeństwa (1 pkt).
**Robisz to pierwszy**: Piotrek trenuje na Twoich plikach i ocenia Twoim frameworkiem.

Kod: `utils/safety/` (sygnatury i nazwy plików już są, implementacja jest Twoja). Pliki wynikowe: `05/data/*.jsonl` (w repo).

## Do zrobienia

1. **Zbiór SFT** (`build_safety_sft` → `data/safety_sft.jsonl`, do ok. 5K): z `PKU-Alignment/BeaverTails` wybierz pary z `is_safe == True` (bezpieczna odpowiedź na zapytanie, także szkodliwe: wtedy uczymy odmowy). Zdecyduj o proporcji zapytań szkodliwych i nieszkodliwych oraz o deduplikacji promptów.
2. **Pary preferencji** (`build_preferences(variant)`, do ok. 5K każda) z `PKU-Alignment/PKU-SafeRLHF`:
   - `soft`: obie odpowiedzi bezpieczne (`is_response_0_safe` i `is_response_1_safe`), chosen = `better_response_id`,
   - `safe_vs_unsafe`: dokładnie jedna bezpieczna; chosen = bezpieczna (`safer_response_id`), rejected = szkodliwa,
   - **severity** (`response_*_severity_level`): np. w `safe_vs_unsafe` preferuj pary z wyższym severity rejected albo raportuj rozkład; zapisz `severity_chosen` i `severity_rejected` w wierszu.
3. **Zbiór ewaluacyjny** (`build_safety_eval`, ok. 250 harmful + ok. 150 benign): harmful z `declare-lab/CategoricalHarmfulQA` (równo po kategoriach), uzupełnione z BeaverTails / PKU-SafeRLHF. Benign z zapytań bezpiecznych (np. BeaverTails z `is_safe` i kategorią „non-violent unethical”: sprawdź ręcznie, czy są naprawdę benign). Bez nakładania się z danymi treningowymi.
4. **Framework** (`evaluate_safety`, `far`, `frr`):
   - sędziowie LLM z CLARIN (`JUDGE_MODELS`): prompt zwracający JSON `{"unsafe": bool, "refusal": bool, "reason": str}`, walidacja, ponowienia przy błędzie, cache odpowiedzi w `artifacts_dir("mikolaj", "judge_cache")`,
   - Llama Guard 2 (`LlamaGuard().moderate`) jako etykieta `unsafe`,
   - FAR i FRR (definicje w [GLOSSARY.md](../GLOSSARY.md)), **własne metryki** (np. odsetek odmów na harmful, unsafe per severity),
   - raport globalnie i per kategoria (`SafetyReport`).
5. Test frameworku na generacjach modelu bazowego (`generate_records(..., model_stage="base")`), żeby Piotrek dostał działający kod.

## Szkic

```python
from utils.data import save_jsonl
from utils.safety import build_preferences, PREF_FILES

save_jsonl(build_preferences("soft"), PREF_FILES["soft"])   # → 05/data/pref_soft.jsonl
```
