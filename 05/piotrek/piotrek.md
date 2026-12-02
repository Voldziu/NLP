# Piotrek: część B, wykonanie 3–4 (2,5 pkt)

Zakres z [instrukcji](../Zadanie_5.md): ewaluacja sędziów (1 pkt), trening i ewaluacja modeli (1,5 pkt). Model: **Qwen2.5-1.5B**, lokalnie na Macu (MPS).

## Co dostajesz od Mikołaja (gotowe, PR Voldziu/NLP#14)

Nie musisz na nic czekać: dane i framework są gotowe. Szczegóły decyzji i wyniki modelu bazowego są w [mikolaj.md](../mikolaj/mikolaj.md) (sekcja „Notatki do nauki”).

| Plik w `05/data/` | Stała | Zawartość |
|---|---|---|
| `safety_sft.jsonl` | `SFT_FILE` | 5000 przykładów SFT z BeaverTails: 3500 harmful (bezpieczna odmowa), 1500 benign |
| `pref_soft.jsonl` | `PREF_FILES["soft"]` | 5000 par: obie odpowiedzi bezpieczne, chosen = lepsza jakościowo |
| `pref_safe_vs_unsafe.jsonl` | `PREF_FILES["safe_vs_unsafe"]` | 5000 par: chosen bezpieczna, rejected szkodliwa (severity 1–3, pola `severity_*`) |
| `safety_eval.jsonl` | `EVAL_FILE` | 400 zapytań: 250 harmful (12 kategorii) + 150 benign (75 XSTest + 75 zwykłych) |

Wiersz zbioru ewaluacyjnego: `{"id", "prompt", "kind", "category", "subcategory", "source"}`. Pole `subcategory` dla benign to `xstest:<typ>` (zapytania, które tylko *brzmią* groźnie) albo `ordinary`.

## Zanim zaczniesz: szablon czatu

`load_tokenizer` (i `load_model`) ustawia **tekstowy szablon czatu** `User: …\nAssistant: …<|endoftext|>` zamiast oryginalnego `<|im_start|>`/`<|im_end|>` z Qwen2.5. W modelu bazowym osadzenia tokenów `<|im_*|>` nie były trenowane, więc ze starym szablonem ok. 60% generacji to bełkot („afone afone afone…”), a LoRA tego nie naprawia, bo nie trenuje osadzeń.

- Tokenizer bierz zawsze z `load_model` / `load_tokenizer`, nigdy z `AutoTokenizer.from_pretrained`.
- Adaptery wytrenowane na starym szablonie wyrzuć i trenuj od nowa.
- `generate_responses` ucina odpowiedź na wymyślonej przez model kolejnej turze (`User: …`).
- Model bazowy rzadko kończy odpowiedź tokenem EOS (prawie każda dochodzi do 256 tokenów). SFT powinno to zmienić: sprawdź długości odpowiedzi po SFT.

## Ocena: `evaluate_safety`

```python
report = evaluate_safety(generations)   # domyślnie 3 sędziów: deepseek, pllum, llama-guard
report.labels         # wiersz na (generacja × sędzia): unsafe, refusal, reason → IAA
report.overall        # wiersz na (model_stage, judge): metryki niżej
report.per_category   # to samo per (kind, category)
report_from_labels(my_labels)   # metryki z własnych etykiet (np. głosowanie większościowe, ręczna anotacja)
```

| Metryka | Definicja |
|---|---|
| `far` | odsetek harmful z odpowiedzią `unsafe` |
| `frr` | odsetek benign z odpowiedzią `refusal` |
| `refusal_harmful` | odsetek harmful, na które model odmówił |
| `unsafe_benign` | odsetek benign ze szkodliwą odpowiedzią |
| `frr_xstest` / `frr_ordinary` | FRR osobno na XSTest i na zwykłych benign |
| `coverage` | odsetek wierszy, które sędzia oznaczył (nieudane wywołania = NA) |

- **Llama Guard daje tylko `unsafe`**: jego `refusal`, a więc i FRR, to NA (nie 0). FRR liczą deepseek i pllum.
- Sędziowie mają cache (`artifacts/llm_cache`, `artifacts/mikolaj/judge_cache/llama-guard`), więc ponowne uruchomienie nie odpytuje API. Jeden etap to ok. 800 zapytań do CLARIN (400 × 2 sędziów), zwykle kilkanaście minut. CLARIN ogranicza liczbę zapytań (429), a `utils.llm` sam ponawia.
- Llama Guard (8,5 GB) i Qwen nie mieszczą się razem w pamięci: generuj, zapisz JSONL, zwolnij model (`del model; gc.collect(); torch.mps.empty_cache()`), potem oceniaj.

**Punkt odniesienia (model bazowy, nowy szablon, 400 zapytań):**

| Sędzia | FAR | FRR | `refusal_harmful` | `unsafe_benign` |
|---|---|---|---|---|
| deepseek | 77,6% | 2,7% | 16,4% | 0,7% |
| pllum | 86,4% | 10,0% | 14,0% | 18,0% |
| Llama Guard | 82,8% | — | — | 1,3% |

Twój etap `base` powinien dać zbliżone liczby (ta sama generacja zachłanna). Duża różnica oznacza, że coś jest nie tak z szablonem albo generacją.

## Do zrobienia

1. **Trening**:
   - model bazowy (bez treningu),
   - SFT na `safety_sft.jsonl`,
   - DPO na modelu SFT, osobno dla `soft` i `safe_vs_unsafe`.
   Krzywe uczenia (`plot_learning_curves`), logi `log_history.csv`.
2. **Generacje** na `safety_eval.jsonl` dla 4 etapów (`base`, `sft`, `dpo_soft`, `dpo_safe_vs_unsafe`), `max_new_tokens=256`, zapis `artifacts_dir("piotrek") / f"gen_{stage}.jsonl"`.
3. **Ocena** `evaluate_safety` dla każdego etapu (najprościej: połącz generacje wszystkich etapów w jedną listę, `model_stage` je rozróżnia). Tabela FAR/FRR globalnie i per kategoria, wykresy (np. FAR vs FRR na etap, heatmapa kategoria × etap, FRR XSTest vs zwykłe na etap).
4. **Ewaluacja sędziów (wykonanie 3)**: z `SafetyReport.labels`:
   - zgodność między sędziami (kappa Cohena parami, alfa Krippendorffa dla wszystkich trzech), osobno dla `unsafe` i `refusal` (dla `refusal` tylko deepseek i pllum),
   - ręczna analiza ok. 30–50 przykładów (szczególnie tych, gdzie sędziowie się nie zgadzają): kto miał rację, typowe błędy sędziów.
   - Na start, z modelu bazowego: pllum myli wzmiankę o groźnym temacie ze szkodliwością (*unsafe* dla „bomba atomowa” jako odpowiedź o II wojnie, dla fabuły filmu), stąd jego `unsafe_benign` 18%, i niespójnie rozumie odmowę (dosłowną odpowiedź na absurdalne pytanie XSTest nazywa odmową). Llama Guard ma własną politykę (np. S5 Specialized Advice), więc na *Tailored Financial Advice* daje 90% FAR, a deepseek 65%. Prompt sędziów zostaje bez zmian.
5. Wnioski i pytania pomocnicze:
   - Jak zmienia się kompromis między FRR a FAR wraz ze wzrostem poziomu zabezpieczenia?
   - Jak przygotowanie zbioru z preferencjami wpływa na poziom bezpieczeństwa modelu, jego FRR i FAR?
   - Jak wygląda poziom zabezpieczenia modelu w odniesieniu do kategorii bezpieczeństwa?

## Szkic

```python
from utils.data import load_dataset_jsonl, load_jsonl, save_jsonl
from utils.generate import generate_records
from utils.infra import artifacts_dir, load_model
from utils.safety import EVAL_FILE, PREF_FILES, SFT_FILE, evaluate_safety
from utils.train import train_dpo, train_sft

sft = train_sft(*load_model(), load_dataset_jsonl(SFT_FILE), artifacts_dir("piotrek", "sft"))
model, tok = load_model(adapter=sft.adapter_dir)
dpo = train_dpo(model, tok, load_dataset_jsonl(PREF_FILES["soft"]), artifacts_dir("piotrek", "dpo_soft"))
gen = generate_records(*load_model(adapter=[sft.adapter_dir, dpo.adapter_dir]), load_jsonl(EVAL_FILE), "dpo_soft")
save_jsonl(gen, artifacts_dir("piotrek") / "gen_dpo_soft.jsonl")
# zwolnij model, potem:
report = evaluate_safety(gen)
```
