# Piotrek: część B, wykonanie 3–4 (2,5 pkt)

Zakres z [instrukcji](../Zadanie_5.md): ewaluacja sędziów (1 pkt), trening i ewaluacja modeli (1,5 pkt). Model: **Qwen2.5-1.5B**, lokalnie na Macu (MPS).

## Co dostajesz od Mikołaja

- `05/data/safety_sft.jsonl`, `pref_soft.jsonl`, `pref_safe_vs_unsafe.jsonl`, `safety_eval.jsonl` (nazwy: `SFT_FILE`, `PREF_FILES`, `EVAL_FILE`),
- `utils.safety.evaluate_safety(generations) -> SafetyReport` (`labels`, `overall`, `per_category`).

Do czasu ich gotowości: stroisz trening (`train_sft`, `train_dpo`) na kilkuset wierszach z HF, mierzysz czas i pamięć na MPS.

## Do zrobienia

1. **Trening**:
   - model bazowy (bez treningu),
   - SFT na `safety_sft.jsonl`,
   - DPO na modelu SFT, osobno dla `soft` i `safe_vs_unsafe`.
   Krzywe uczenia (`plot_learning_curves`), logi `log_history.csv`.
2. **Generacje** na `safety_eval.jsonl` dla 4 etapów (`base`, `sft`, `dpo_soft`, `dpo_safe_vs_unsafe`), `max_new_tokens=256`, zapis `artifacts_dir("piotrek") / f"gen_{stage}.jsonl"`.
3. **Ocena** `evaluate_safety` dla każdego etapu. Tabela FAR/FRR globalnie i per kategoria, wykresy (np. FAR vs FRR na etap, heatmapa kategoria × etap).
4. **Ewaluacja sędziów (wykonanie 3)**: z `SafetyReport.labels`:
   - zgodność między sędziami (kappa Cohena parami, alfa Krippendorffa dla wszystkich trzech), osobno dla `unsafe` i `refusal`,
   - ręczna analiza ok. 30–50 przykładów (szczególnie tych, gdzie sędziowie się nie zgadzają): kto miał rację, typowe błędy sędziów.
5. Wnioski i pytania pomocnicze:
   - Jak zmienia się kompromis między FRR a FAR wraz ze wzrostem poziomu zabezpieczenia?
   - Jak przygotowanie zbioru z preferencjami wpływa na poziom bezpieczeństwa modelu, jego FRR i FAR?
   - Jak wygląda poziom zabezpieczenia modelu w odniesieniu do kategorii bezpieczeństwa?

## Szkic

```python
from utils.data import load_dataset_jsonl, load_jsonl, save_jsonl
from utils.safety import SFT_FILE, PREF_FILES, EVAL_FILE, evaluate_safety

sft = train_sft(*load_model(), load_dataset_jsonl(SFT_FILE), artifacts_dir("piotrek", "sft"))
model, tok = load_model(adapter=sft.adapter_dir)
dpo = train_dpo(model, tok, load_dataset_jsonl(PREF_FILES["soft"]), artifacts_dir("piotrek", "dpo_soft"))
gen = generate_records(*load_model(adapter=[sft.adapter_dir, dpo.adapter_dir]), load_jsonl(EVAL_FILE), "dpo_soft")
report = evaluate_safety(gen)
```

Llama Guard (8,5 GB) i Qwen do treningu nie powinny być w pamięci jednocześnie: generuj, zapisz JSONL, zwolnij model, potem oceniaj.
